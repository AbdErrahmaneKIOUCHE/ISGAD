import numpy as np
import pytest

from isgad.branches import class_histogram, d_branch
from isgad.engine import StreamGED, make_bank
from isgad.synthetic import (PRESETS, SyntheticConfig, generate_stream, num_classes, prefix_classes,
                             prefix_with_classes)


def test_generator_shapes_types_and_determinism():
    cfg = SyntheticConfig(n_vertices=300, n_edges=2000, n_types=3, n_labels=5, sink_fraction=0.5)
    e1 = generate_stream(cfg, 7)
    e2 = generate_stream(cfg, 7)
    assert all(np.array_equal(a, b) for a, b in zip(e1, e2))
    src, st, dst, dt, lab = e1
    assert all(len(x) == 2000 for x in e1)
    assert src.max() < 300 and dst.max() < 300
    assert st.max() < 3 and dt.max() < 3 and lab.max() < 5 and cfg.L == 5
    # every vertex keeps one type
    vt = {}
    for v, t in zip(np.concatenate([src, dst]), np.concatenate([st, dt])):
        assert vt.setdefault(int(v), int(t)) == int(t)
    # a different seed gives a different stream
    assert not np.array_equal(generate_stream(cfg, 8)[0], src)


def test_sinks_have_no_out_edges_and_uniform_activities():
    cfg = SyntheticConfig(n_vertices=200, n_edges=5000, sink_fraction=0.9, alpha_out=None, alpha_in=None)
    src, _, dst, _, _ = generate_stream(cfg, 1)
    assert np.unique(src).size <= 0.2 * 200  # about 10 % of the vertices can send edges
    assert np.unique(dst).size > 0.9 * 200
    with pytest.raises(ValueError):
        generate_stream(cfg.with_(alpha_out=1.0), 0)
    with pytest.raises(ValueError):
        SyntheticConfig(n_types=4, n_labels=8, vocab=4).L


def test_prefix_classes_and_target():
    cfg = PRESETS["diverse"].with_(n_edges=3000)
    e = generate_stream(cfg, 3)
    pts = np.array([1, 10, 100, 1000, 3000])
    assert prefix_classes(e, cfg.L, pts).tolist() == [num_classes(e, cfg.L, int(q)) for q in pts]
    k = prefix_with_classes(e, cfg.L, 200)
    assert num_classes(e, cfg.L, k) >= 200 > num_classes(e, cfg.L, k - 1)


def test_padded_vocabulary_keeps_values():
    cfg = SyntheticConfig(n_vertices=50, n_edges=400, n_types=2, n_labels=3)
    G = generate_stream(cfg, 0)
    P = class_histogram(*generate_stream(cfg, 1), cfg.L)
    P16 = class_histogram(*generate_stream(cfg, 1), 16)
    a = StreamGED(make_bank([P], cfg.L))
    b = StreamGED(make_bank([P16], 16))
    va, _ = a.add_edges(*G, record_at=np.arange(401))
    vb, _ = b.add_edges(*G, record_at=np.arange(401))
    assert (va == vb).all()
    assert va[-1, 0] == d_branch(class_histogram(*G, cfg.L), P)
