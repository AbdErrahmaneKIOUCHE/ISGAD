# ISGAD vs LEADS on LEADS's own StreamSpot protocol

The comparison that matters for the follow-up paper: ISGAD against LEADS (Kiouche, Lagraa, Amrouche, Seba,
Pattern Recognition 2021) on LEADS's protocol. UNICORN SC-1 / SC-2, ProvMirage and the StreamSpot method are out of
scope here. The reading of these tables is in `RESULTS.md`; this file holds every table.

## Protocol

- StreamSpot (`data/streamspot-dataset-001.tsv` of the LEADS repository, 700 graphs; attacks 300-399 drive-by
  download and 600-699 Java), sub-datasets ALL / GFC / YDC / YDG, training rates tau = 25 / 50 / 75 % with the
  paper splits (`data/splits/streamspot/train_<tau>.txt`). That gives 12 settings.
- Seed 23, test graphs streamed in groups of P = 50 with their edges interleaved at random, a snapshot every
  10,000 edges, stage grid q_i = round(2^(i/4)). The metrics are those of `leads.evaluation` /
  `leads summarize --stream`, plus a few derived from the same run files (mean prefix AUC over the stage grid,
  per-family misses and delays that count never-flagged attacks).
- Every cell is evaluated by the harness `isgad.leadsproto`. It uses LEADS's own split, k-medoids models, stage
  models, thresholds and `evaluate_run`. The stream interleaving of `leads-core detect` is re-implemented and
  proven identical (gate below). Driver: `scripts/leads_protocol_run.py`.

**Two LEADS baselines.** The published LEADS detector is the *original* one: clusters of complete training graphs,
every test graph classified after each edge. The *stage-wise* detector (one k-medoids model and threshold set per
stage of the grid) is an optional mode of the LEADS repository, marked "optional, not in the paper" in its README:
an unpublished extension by the same authors. Both are reported; the stage-wise one is the strong baseline.

**Representations** (vector files `results/leads_protocol/vectors/<rep>/<SUBSET>_tau<T>.npz`; every stage state
q < |E_G| plus the complete state):

- `leads`: the LEADS embedding, M = 25. These are the exact vectors of LEADS's seed-23 run of each setting.
- `isgad-dB`: ISGAD's canonical d_B feature vector with m = 10 prototype graphs (20 columns: normalised d_B and
  residual).
- `isgad-dBplus`: the one-sided d_B+ (11 columns: log1p of each d_B+ and their minimum).
- `concat`: leads (+) isgad-dB.
  - Every column is z-scored with the mean and the population sd of the reference states. These are all rows of
    the training graphs that are not ISGAD prototypes; test graphs never enter the fit.
  - Each block is then divided by sqrt(its number of columns), so the 25 LEADS columns and the 20 d_B columns
    carry the same total variance.
  - The map is one affine map per setting, not one per stage. The contract stores a single row for a graph
    shorter than a stage, and that row serves every later stage, so a per-stage scaling cannot be applied
    consistently.

**Controls** (`controls` command; same states, other reference sets or columns):

- `leads-eqref`: LEADS's vectors with ISGAD's 10 prototype graphs left out of every reference set, so that the
  LEADS and ISGAD cells use exactly the same reference graphs.
- `leads-randref`: LEADS's vectors with 10 random training graphs left out instead (same number per activity as
  ISGAD's prototypes, one fixed draw).
- `concat-leadsblock`: the 25 LEADS columns of `concat` (same z-scoring, same reference set), to separate what the
  d_B block adds from what the scaling does.

**Detectors:**

- `leads-cluster`: LEADS stage-wise k-medoids with per-cluster thresholds (the default of LEADS's stage-wise mode).
- `leads-oof`: the same with one out-of-fold threshold per stage.
- `lof-k5`: ISGAD's log-LOF with k = 5.
- `knn-k1`: ISGAD's distance to the nearest reference state.

Both ISGAD detectors use out-of-fold thresholds (alpha = 0.01, 5 folds of whole training graphs) and ISGAD's tie
rule. The stream AUC / AP ranks by score / threshold of the stage model, which is LEADS's `ratio` convention. Each
detector family was designed with its own representation in view (LEADS's k-medoids for its embedding; ISGAD's
detectors on ISGAD's features).

**Reference rows** come from LEADS's own runs (`results/leads_protocol/leads_reference`, 208/208 README cells
reproduced): the original detector, and the stage-wise detectors with per-cluster and with OOF thresholds.

**Reference sets.** ISGAD's 10 prototype graphs are training graphs at distance 0 from themselves. They are left
out of every reference set of the isgad-dB, isgad-dBplus and concat cells. The `leads` cells use all training
graphs, as LEADS does; the `leads-eqref` cells use the same reference graphs as the ISGAD cells. ISGAD's prototypes
are picked by a spanning (farthest-point) selection, so they are among the most spread-out benign training graphs:
leaving them out tightens the thresholds of any detector (see the reference-set controls).

**Hyper-parameters that saw StreamSpot labels before this comparison.** ISGAD: kNN k = 1 and the d_B view `both`
(normalised + residual) were chosen among ISGAD's own StreamSpot ablations (ALL, 5 splits, with attack labels);
m = 10, LOF k = 5, alpha = 0.01 and 4 stages per doubling were fixed in advance. The best ISGAD cell below
(d_B+ x kNN k = 1) was then picked on the seed-23 test results. LEADS: M = 25 is the reference value of the LEADS
paper's Table 2, which varies M on StreamSpot (ALL, tau = 75 %), and the stage-wise mode and its options were designed
and evaluated on the same StreamSpot data (LEADS README).

**Means over settings** use the population sd (ddof = 0), as the README's stage-wise table does. The 12 settings
share graphs, so the paired tests are descriptive only.

**Reproduce** (from the ISGAD repository with `PYTHONPATH=src`):

```
python scripts/leads_protocol_run.py concat
python scripts/leads_protocol_run.py controls
python scripts/leads_protocol_run.py grid --workers 12
python scripts/leads_protocol_run.py gate
python scripts/leads_protocol_run.py seeds --workers 12 --best isgad-dBplus:knn-k1 \
    --extra leads:lof-k5 leads:knn-k1 leads-eqref:leads-cluster leads-eqref:lof-k5 leads-eqref:knn-k1
python scripts/leads_protocol_run.py ties --workers 12
python scripts/leads_protocol_run.py tables
```

The run directories are large (snapshots) and stay in the scratch directory. `head2head/runs/<run>/` keeps the
`summary.json`, `harness.json`, `driver.json` (CPU), `final_scores.csv` and `detect_stats.json` of every harness run
(about 60 MB, git-ignored; `head2head.json` keeps every number of these tables). The mean prefix AUC is computed on
the per-stage prefix AUCs of the tie check (scores rounded to 9 significant digits), so `ties` must run before
`tables`.
