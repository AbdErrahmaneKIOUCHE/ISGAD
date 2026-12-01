"""The LEADS-protocol harness (isgad.leadsproto) reproduces `leads run` exactly on LEADS's own vectors (small
synthetic stream of `leads synthetic`), and its external backend carries ISGAD's stage-wise detector unchanged."""

import json

import numpy as np
import pytest

leads = pytest.importorskip("leads")

from isgad import leadsproto  # noqa: E402


def _core():
    from leads.core import CoreNotFoundError, core_binary

    try:
        return core_binary()
    except CoreNotFoundError:
        pytest.skip("leads-core is not built")


def test_mt19937_64_matches_the_cpp_standard():
    # C++ standard [rand.predef]: the 10000th output of a default-constructed mt19937_64 (seed 5489)
    assert int(leadsproto.mt19937_64(5489, 10000)[-1]) == 9981545732273789042


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """A synthetic stream, its LEADS stage-wise runs (cluster and oof thresholds) and LEADS's vector file."""
    _core()
    from leads.config import load_config, project_root
    from leads.pipeline import run_experiment
    from leads.synthetic import generate

    d = tmp_path_factory.mktemp("leadsproto")
    edges = d / "synthetic.tsv"
    classes = generate(edges, n_benign=3, n_attack=1, graphs_per_class=12, min_edges=300, max_edges=900, seed=1)
    over = [f"dataset.edges={edges}", f"dataset.classes={json.dumps(classes)}", "stagewise.enabled=true",
            "stagewise.workers=1", "evaluation.plot=false", "stream.group_size=8", "stream.snapshot_every=500"]
    config = project_root() / "configs" / "synthetic.yaml"
    runs = {}
    for rule in ("cluster", "oof"):
        cfg = load_config(str(config), over + [f"stagewise.threshold={rule}"])
        runs[rule] = d / f"leads_{rule}"
        run_experiment(cfg, runs[rule], echo=False)
    vec = leadsproto.leads_run_vectors(runs["cluster"], d / "vectors" / "leads.npz")
    return {"dir": d, "config": config, "over": over, "runs": runs, "vectors": vec, "classes": classes}


def _evaluate(syn, backend, name, **kw):
    over = [o for o in syn["over"] if not o.startswith(("stagewise.", "stream.group_size"))]
    return leadsproto.evaluate(syn["vectors"], backend, syn["dir"] / name, subset=None, tau=0.5, seed=23,
                               group_size=8, config=syn["config"], overrides=over, workers=1, **kw)


@pytest.mark.parametrize("rule", ["cluster", "oof"])
def test_harness_reproduces_leads_run(synthetic, rule):
    syn = synthetic
    _evaluate(syn, f"leads-{rule}", f"harness_{rule}", original_vectors=syn["runs"][rule] / "train_vectors.tsv")
    cmp = leadsproto.compare_runs(syn["runs"][rule], syn["dir"] / f"harness_{rule}")
    assert cmp["summary"]["differing_fields"] == 0, cmp["summary"]["differences"][:5]
    assert not cmp["summary"]["only_in_reference"] and not cmp["summary"]["only_in_harness"]
    assert cmp["decisions"]["same_layout"]
    assert cmp["decisions"]["differing_decisions"] == 0
    assert cmp["decisions"]["differing_scores_float32"] == 0 and cmp["decisions"]["differing_stages"] == 0
    for name, same in cmp["files"].items():
        if name != "detect_stats.json":
            assert same is not False, name
    assert cmp["files"]["detect_stats.json (all equal)"]


def test_prototype_graphs_left_out(synthetic, tmp_path):
    syn = synthetic
    vf = leadsproto.load_vectors(syn["vectors"])
    protos = [int(g) for g in vf.train_gids[:3]]
    rows = {int(g): vf.rows(g) for g in vf.gids}
    path = leadsproto.save_vectors(tmp_path / "with_protos.npz", vf.gids, None, rows, vf.train_gids, protos,
                                   vf.feature_names, dict(vf.meta, rep="leads-protos"))
    over = [o for o in syn["over"] if not o.startswith(("stagewise.", "stream.group_size"))]
    leadsproto.evaluate(path, "leads-cluster", tmp_path / "run", subset=None, tau=0.5, seed=23, group_size=8,
                        config=syn["config"], overrides=over, workers=1, ties=False)
    model = json.loads((tmp_path / "run" / "model.json").read_text())
    used = {g for c in model["clusters"] for g in c["gids"]}
    assert used == set(int(g) for g in vf.train_gids) - set(protos)
    stage_meta = json.loads((tmp_path / "run" / "stage_models.json").read_text())
    assert all(sum(st["sizes"]) == vf.train_gids.size - 3 for st in stage_meta["stages"])
    harness = json.loads((tmp_path / "run" / "harness.json").read_text())
    assert harness["excluded_prototypes"] == sorted(protos)
    assert harness["reference_graphs"] == vf.train_gids.size - 3


@pytest.mark.parametrize("detector,k", [("lof", 5), ("knn", 1)])
def test_external_backend_is_isgad_evaluate_stagewise(synthetic, detector, k):
    """Scores and alarms of the external backend = those of isgad.experiment.evaluate_stagewise; the snapshots
    carry ISGAD's alarm of the stage of every graph, and the ranking ratio is > 1 exactly for the alarms."""
    from leads.config import Dataset as LeadsDataset, load_config
    from leads.evaluation import load_snapshots

    from isgad.data import Dataset, GraphClass
    from isgad.detectors import stages
    from isgad.experiment import Config, evaluate_stagewise

    syn = synthetic
    name = f"external_{detector}{k}"
    s = _evaluate(syn, "external", name, detector=detector, k=k)
    run = syn["dir"] / name
    train = [int(x.split()[0]) for x in (run / "train_gids.tsv").read_text().splitlines() if x[0] != "#"]
    test = [int(x.split()[0]) for x in (run / "test_gids.tsv").read_text().splitlines() if x[0] != "#"]
    vf = leadsproto.load_vectors(syn["vectors"])
    lc = LeadsDataset(load_config(str(syn["config"]), syn["over"]))
    ds = Dataset("synthetic", [GraphClass(c.name, tuple(c.gids), c.attack) for c in lc.classes], {})

    class Shim:
        def num_edges(self, g):
            return vf.length(g)

    lengths = np.array([vf.length(g) for g in test])
    grid = stages(max(vf.length(g) for g in train + test))
    cfg = Config(subset=None, tau=0.5, seed=23, detector=detector, k=k, stream=False, tie_rule=True)
    ref = evaluate_stagewise(cfg, ds, train, test, {g: vf.rows(g)[1] for g in train + test},
                             {g: vf.rows(g)[0] for g in train + test}, grid, None, lengths, Shim())
    pg = ref["per_graph"]
    mine = leadsproto.isgad_stage_scores(vf, train, test, detector, k, seed=23)
    for q in mine["needed"]:
        ok, sc = mine["scores"][q]
        exp = np.array([pg["score"][str(q)][i] for i in ok], dtype=float)
        assert np.array_equal(sc, exp)
        assert mine["thresholds"][q] == ref["thresholds"][q]
        assert np.array_equal(sc > mine["thresholds"][q], np.array([pg["alarm"][str(q)][i] for i in ok], bool))
    assert np.array_equal(mine["static_alarm"].astype(int), pg["static_alarm"])
    for key in ("auc", "ap", "fpr", "fnr", "tp", "fp"):  # static metrics of the run = ISGAD's static detector
        assert s["static"][key] == ref["static"][key] or (np.isnan(s["static"][key]) and np.isnan(ref["static"][key]))
    # snapshots: ISGAD's alarm of the stage of every graph; ratio > 1 iff alarm
    snaps = load_snapshots(run)
    from leads.stages import read_stage_models

    stage_list, _, _ = read_stage_models(run / "stage_models.tsv")
    for s_i in range(0, snaps.edges.size, max(1, snaps.edges.size // 25)):
        for i in range(snaps.gids.size):
            j = snaps.stage[s_i, i]
            if j < 0:
                assert np.isnan(snaps.score[s_i, i])
                continue
            q = int(stage_list[j])
            ok, sc = mine["scores"][q]
            pos = int(np.flatnonzero(ok == i)[0])
            alarm = sc[pos] > mine["thresholds"][q]
            assert bool(snaps.anomaly[s_i, i]) == alarm
            assert (snaps.score[s_i, i] > 1.0) == alarm
    assert not (run / "train_prefix_vectors.tsv").exists()  # the external backend fits no LEADS model
    # prefix-matched metrics: same AUC as ISGAD's scores at that stage (the ratio is increasing within a stage)
    for qs, m in s["prefix"].items():
        r = ref["prefix"][int(qs)]
        for key in ("auc", "ap", "fpr", "fnr"):
            assert m[key] == r[key] or (np.isnan(m[key]) and np.isnan(r[key])), (qs, key)
    # decisions do not depend on the ranking score
    _evaluate(syn, "external", name + "_raw", detector=detector, k=k, rank="raw", ties=False)
    raw = load_snapshots(syn["dir"] / (name + "_raw"))
    assert np.array_equal(raw.anomaly, snaps.anomaly)
    assert json.loads((syn["dir"] / (name + "_raw") / "summary.json").read_text())["experiment"]["score"] == "distance"
