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

## Verdict

The reading of the tables below, with every number, is in `RESULTS.md` (generated with these tables). In short:

- **On LEADS's own protocol, ISGAD's representations (d_B, d_B+) do not beat LEADS's embedding.** With the same
  detector and the same reference graphs (`leads-eqref` cells), every ISGAD cell has a lower mean prefix AUC and a
  lower complete-graph AUC; its stream AUC is higher on average in 3 of the 8 same-detector cells, never in more than
  8 settings of 12, and those cells flag fewer of the attack graphs. d_B+ never flags many drive-by attack graphs.
- **The reference sets differed in the first version of this table.** The ISGAD cells leave ISGAD's 10 prototype
  graphs (the most spread-out benign training graphs) out of their reference sets; the `leads` cells keep them.
  Leaving the same graphs out of LEADS's reference sets lowers LEADS's stream AUC and raises its benign alarms under
  all four detectors; leaving 10 random graphs out changes much less, except the stream AUC under kNN and OOF
  thresholds. Every comparison is now given both ways.
- **ISGAD is never earlier.** Per attack family (misses counted as never flagged), no ISGAD cell flags Java or
  drive-by graphs earlier than LEADS in any setting. LEADS's median delay is taken over the detected attacks only.
- **The pre-completion metrics rest on the first group of 50 test graphs**, with the same attack graphs in GFC, YDC
  and YDG at the same tau. Seed 23 is LEADS's best seed on the FPR before the first complete attack; over five seeds
  d_B's is higher and d_B+ x kNN ties.
- **What carries over is the stage-wise detector.** ISGAD's LOF / kNN stage detectors with out-of-fold thresholds,
  run on LEADS's vectors, flag fewer benign graphs than LEADS's per-cluster thresholds at every seed and with either
  reference set, still flagging every attack graph as run. They are generic detectors working at another operating
  point: a detector result, not a result about the GED representation.
- **Against the published LEADS detector** (clusters of complete graphs), every ISGAD cell is far better before
  completion; LEADS's own stage-wise mode (optional, not in the LEADS paper) is better still.
- **Cost:** COST.md's controlled ratios (about two orders of magnitude more CPU per edge) are the cost comparison;
  the CPU table below is indicative only.

## Gate: the harness reproduces LEADS's own stage-wise runs

The 24 runs `leads` x `leads-cluster` / `leads-oof` (12 settings, seed 23, everything taken from the vector files) against LEADS's own `leads run` directories of the same settings: PASSED. 0 differing summary.json fields out of 21,360 compared (every leaf except timings and environment, exact equality); 0 differing decisions out of 36,651,200 (test graph x snapshot); 0 differing float32 scores. The original models differ only in the last bits (LEADS clusters a batch embedding of the complete training graphs, the vector files hold the streaming one): same clusters in all 24 runs: True, centroids within 1.3e-13, thresholds within 2.1e-13. Report: `results/leads_protocol/head2head/gate_leads_reference.json`.

## Main table: means over the 12 settings (seed 23)

`median delay` is LEADS's own metric (median over the attacks that are flagged); `median delay, misses = never` counts every attack graph (a graph never flagged counts as +inf). `final` = the deployed detector's decisions at the end of the stream (LEADS's Table 4 setting); static AUC = complete test graphs scored by each detector's own complete-graph model. The first three rows are LEADS's own runs; the `original` detector is the one of the published paper. Exact values in `head2head.json` (`table_a`).

| cell | AUC (stream) | mean prefix AUC (q >= 1,024) | AUC (pre-compl.) | FPR (pre-compl.) | FPR (growing benign) | benign ever alarmed | attacks detected | median delay (edges) | median delay, misses = never | AUC@9.7k | final AUC | final FNR | AUC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| LEADS original (published detector) (LEADS's own run) | 0.932 | 0.577 | 0.630 | 1.000 | 0.526 | 1.000 | 1.000 | 1 | 1 | 0.262 | 1.000 | 0.000 | 1.000 |
| LEADS stage-wise, per-cluster thr. (LEADS's own run) | 0.969 | 0.705 | 0.797 | 0.005 | 0.016 | 0.204 | 1.000 | 6,674 | 6,674 | 0.733 | 0.993 | 0.124 | 1.000 |
| LEADS stage-wise, OOF thr. (LEADS's own run) | 0.931 | 0.706 | 0.799 | 0.009 | 0.021 | 0.218 | 0.998 | 4,965 | 6,362 | 0.751 | 0.950 | 0.201 | 1.000 |
| LEADS (M=25) x LEADS stage-wise, per-cluster thr. | 0.969 | 0.705 | 0.797 | 0.005 | 0.016 | 0.204 | 1.000 | 6,674 | 6,674 | 0.733 | 0.993 | 0.124 | 1.000 |
| LEADS (M=25) x LEADS stage-wise, OOF thr. | 0.931 | 0.706 | 0.799 | 0.009 | 0.021 | 0.218 | 0.998 | 4,965 | 6,362 | 0.751 | 0.950 | 0.201 | 1.000 |
| LEADS (M=25) x ISGAD LOF k=5, OOF thr. | 0.976 | 0.709 | 0.801 | 0.005 | 0.014 | 0.151 | 1.000 | 6,854 | 6,854 | 0.787 | 0.992 | 0.043 | 1.000 |
| LEADS (M=25) x ISGAD kNN k=1, OOF thr. | 0.965 | 0.714 | 0.811 | 0.007 | 0.012 | 0.120 | 1.000 | 7,387 | 7,387 | 0.775 | 0.986 | 0.051 | 1.000 |
| ISGAD d_B (m=10) x LEADS stage-wise, per-cluster thr. | 0.944 | 0.695 | 0.786 | 0.022 | 0.025 | 0.254 | 0.995 | 5,355 | 6,229 | 0.762 | 0.965 | 0.244 | 0.935 |
| ISGAD d_B (m=10) x LEADS stage-wise, OOF thr. | 0.932 | 0.693 | 0.777 | 0.023 | 0.028 | 0.241 | 0.922 | 4,727 | 5,937 | 0.751 | 0.950 | 0.301 | 0.935 |
| ISGAD d_B (m=10) x ISGAD LOF k=5, OOF thr. | 0.813 | 0.684 | 0.779 | 0.021 | 0.027 | 0.205 | 0.953 | 5,225 | 6,490 | 0.741 | 0.817 | 0.430 | 0.994 |
| ISGAD d_B (m=10) x ISGAD kNN k=1, OOF thr. | 0.937 | 0.697 | 0.784 | 0.017 | 0.020 | 0.153 | 0.955 | 5,083 | 6,593 | 0.744 | 0.956 | 0.152 | 0.986 |
| ISGAD d_B+ (m=10) x LEADS stage-wise, per-cluster thr. | 0.914 | 0.660 | 0.766 | 0.018 | 0.028 | 0.224 | 0.855 | 4,811 | 8,227 | 0.763 | 0.939 | 0.278 | 0.971 |
| ISGAD d_B+ (m=10) x LEADS stage-wise, OOF thr. | 0.949 | 0.665 | 0.776 | 0.016 | 0.025 | 0.188 | 0.921 | 4,982 | 7,053 | 0.778 | 0.977 | 0.133 | 0.971 |
| ISGAD d_B+ (m=10) x ISGAD LOF k=5, OOF thr. | 0.901 | 0.657 | 0.763 | 0.017 | 0.030 | 0.212 | 0.900 | 4,841 | 7,754 | 0.745 | 0.914 | 0.374 | 0.979 |
| ISGAD d_B+ (m=10) x ISGAD kNN k=1, OOF thr. | 0.960 | 0.671 | 0.785 | 0.014 | 0.019 | 0.161 | 0.937 | 5,294 | 7,259 | 0.789 | 0.984 | 0.142 | 0.990 |
| LEADS (+) d_B x LEADS stage-wise, per-cluster thr. | 0.934 | 0.709 | 0.804 | 0.013 | 0.032 | 0.256 | 1.000 | 5,614 | 5,614 | 0.768 | 0.950 | 0.234 | 0.961 |
| LEADS (+) d_B x LEADS stage-wise, OOF thr. | 0.947 | 0.707 | 0.802 | 0.011 | 0.032 | 0.224 | 0.989 | 6,536 | 7,110 | 0.763 | 0.963 | 0.187 | 0.961 |
| LEADS (+) d_B x ISGAD LOF k=5, OOF thr. | 0.962 | 0.714 | 0.807 | 0.007 | 0.023 | 0.181 | 1.000 | 6,208 | 6,208 | 0.796 | 0.977 | 0.164 | 0.995 |
| LEADS (+) d_B x ISGAD kNN k=1, OOF thr. | 0.958 | 0.712 | 0.810 | 0.007 | 0.021 | 0.157 | 0.982 | 6,211 | 6,381 | 0.793 | 0.976 | 0.067 | 0.984 |
| LEADS (M=25), ISGAD's reference set x LEADS stage-wise, per-cluster thr. | 0.962 | 0.708 | 0.799 | 0.007 | 0.027 | 0.236 | 1.000 | 6,609 | 6,609 | 0.746 | 0.984 | 0.074 | 0.999 |
| LEADS (M=25), ISGAD's reference set x LEADS stage-wise, OOF thr. | 0.926 | 0.708 | 0.798 | 0.008 | 0.027 | 0.229 | 0.999 | 5,870 | 6,292 | 0.756 | 0.945 | 0.194 | 0.999 |
| LEADS (M=25), ISGAD's reference set x ISGAD LOF k=5, OOF thr. | 0.963 | 0.709 | 0.802 | 0.007 | 0.022 | 0.186 | 1.000 | 6,118 | 6,630 | 0.784 | 0.980 | 0.043 | 1.000 |
| LEADS (M=25), ISGAD's reference set x ISGAD kNN k=1, OOF thr. | 0.946 | 0.714 | 0.812 | 0.007 | 0.023 | 0.144 | 0.999 | 7,152 | 7,387 | 0.777 | 0.967 | 0.101 | 1.000 |
| LEADS (M=25), 10 random graphs out x LEADS stage-wise, per-cluster thr. | 0.969 | 0.706 | 0.799 | 0.006 | 0.020 | 0.216 | 1.000 | 5,776 | 5,776 | 0.745 | 0.994 | 0.128 | 0.999 |
| LEADS (M=25), 10 random graphs out x LEADS stage-wise, OOF thr. | 0.920 | 0.707 | 0.799 | 0.008 | 0.021 | 0.249 | 0.994 | 5,250 | 5,959 | 0.757 | 0.939 | 0.203 | 0.999 |
| LEADS (M=25), 10 random graphs out x ISGAD LOF k=5, OOF thr. | 0.976 | 0.709 | 0.801 | 0.006 | 0.015 | 0.162 | 1.000 | 6,854 | 6,854 | 0.782 | 0.992 | 0.091 | 1.000 |
| LEADS (M=25), 10 random graphs out x ISGAD kNN k=1, OOF thr. | 0.953 | 0.714 | 0.811 | 0.006 | 0.013 | 0.116 | 1.000 | 7,149 | 7,149 | 0.778 | 0.975 | 0.092 | 1.000 |
| concat, LEADS block only x LEADS stage-wise, per-cluster thr. | 0.954 | 0.708 | 0.800 | 0.014 | 0.030 | 0.244 | 1.000 | 5,913 | 6,084 | 0.775 | 0.976 | 0.047 | 0.962 |
| concat, LEADS block only x LEADS stage-wise, OOF thr. | 0.958 | 0.706 | 0.798 | 0.008 | 0.034 | 0.211 | 0.986 | 5,424 | 7,635 | 0.766 | 0.980 | 0.119 | 0.962 |
| concat, LEADS block only x ISGAD LOF k=5, OOF thr. | 0.973 | 0.709 | 0.801 | 0.007 | 0.021 | 0.183 | 1.000 | 7,020 | 7,020 | 0.797 | 0.988 | 0.017 | 0.996 |
| concat, LEADS block only x ISGAD kNN k=1, OOF thr. | 0.964 | 0.713 | 0.811 | 0.007 | 0.023 | 0.159 | 0.978 | 5,807 | 6,381 | 0.792 | 0.987 | 0.055 | 0.990 |

## (a) Mean ± sd over the 12 settings (seed 23)

Detection of growing graphs (`leads summarize --stream` metrics):

| cell | AUC (stream) | AUC (pre-compl.) | FPR (pre-compl.) | FPR (growing benign) | benign ever alarmed | attacks detected | median delay (edges) | AUC@4.9k | AUC@9.7k | AUC@13.8k | AUC@19.5k |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LEADS original (published detector) (LEADS's own run) | 0.932 ± 0.026 | 0.630 ± 0.020 | 1.000 ± 0.000 | 0.526 ± 0.096 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1 ± 0 | 0.571 ± 0.140 | 0.262 ± 0.030 | 0.600 ± 0.033 | 1.000 ± 0.000 |
| LEADS stage-wise, per-cluster thr. (LEADS's own run) | 0.969 ± 0.010 | 0.797 ± 0.051 | 0.005 ± 0.007 | 0.016 ± 0.006 | 0.204 ± 0.055 | 1.000 ± 0.000 | 6,674 ± 2,831 | 0.788 ± 0.125 | 0.733 ± 0.039 | 0.743 ± 0.018 | 0.999 ± 0.002 |
| LEADS stage-wise, OOF thr. (LEADS's own run) | 0.931 ± 0.076 | 0.799 ± 0.053 | 0.009 ± 0.007 | 0.021 ± 0.008 | 0.218 ± 0.042 | 0.998 ± 0.002 | 4,965 ± 2,134 | 0.788 ± 0.125 | 0.751 ± 0.049 | 0.748 ± 0.021 | 0.998 ± 0.002 |
| LEADS (M=25) x LEADS stage-wise, per-cluster thr. | 0.969 ± 0.010 | 0.797 ± 0.051 | 0.005 ± 0.007 | 0.016 ± 0.006 | 0.204 ± 0.055 | 1.000 ± 0.000 | 6,674 ± 2,831 | 0.788 ± 0.125 | 0.733 ± 0.039 | 0.743 ± 0.018 | 0.999 ± 0.002 |
| LEADS (M=25) x LEADS stage-wise, OOF thr. | 0.931 ± 0.076 | 0.799 ± 0.053 | 0.009 ± 0.007 | 0.021 ± 0.008 | 0.218 ± 0.042 | 0.998 ± 0.002 | 4,965 ± 2,134 | 0.788 ± 0.125 | 0.751 ± 0.049 | 0.748 ± 0.021 | 0.998 ± 0.002 |
| LEADS (M=25) x ISGAD LOF k=5, OOF thr. | 0.976 ± 0.014 | 0.801 ± 0.066 | 0.005 ± 0.006 | 0.014 ± 0.010 | 0.151 ± 0.056 | 1.000 ± 0.000 | 6,854 ± 2,644 | 0.785 ± 0.123 | 0.787 ± 0.078 | 0.753 ± 0.040 | 0.997 ± 0.004 |
| LEADS (M=25) x ISGAD kNN k=1, OOF thr. | 0.965 ± 0.031 | 0.811 ± 0.068 | 0.007 ± 0.007 | 0.012 ± 0.009 | 0.120 ± 0.036 | 1.000 ± 0.000 | 7,387 ± 3,233 | 0.812 ± 0.108 | 0.775 ± 0.078 | 0.765 ± 0.062 | 0.998 ± 0.002 |
| ISGAD d_B (m=10) x LEADS stage-wise, per-cluster thr. | 0.944 ± 0.030 | 0.786 ± 0.043 | 0.022 ± 0.017 | 0.025 ± 0.012 | 0.254 ± 0.059 | 0.995 ± 0.009 | 5,355 ± 2,206 | 0.764 ± 0.047 | 0.762 ± 0.031 | 0.742 ± 0.017 | 0.926 ± 0.119 |
| ISGAD d_B (m=10) x LEADS stage-wise, OOF thr. | 0.932 ± 0.050 | 0.777 ± 0.052 | 0.023 ± 0.020 | 0.028 ± 0.012 | 0.241 ± 0.068 | 0.922 ± 0.169 | 4,727 ± 1,512 | 0.764 ± 0.047 | 0.751 ± 0.025 | 0.744 ± 0.014 | 0.892 ± 0.181 |
| ISGAD d_B (m=10) x ISGAD LOF k=5, OOF thr. | 0.813 ± 0.191 | 0.779 ± 0.031 | 0.021 ± 0.015 | 0.027 ± 0.017 | 0.205 ± 0.062 | 0.953 ± 0.130 | 5,225 ± 1,932 | 0.750 ± 0.000 | 0.741 ± 0.023 | 0.734 ± 0.014 | 0.983 ± 0.023 |
| ISGAD d_B (m=10) x ISGAD kNN k=1, OOF thr. | 0.937 ± 0.069 | 0.784 ± 0.044 | 0.017 ± 0.011 | 0.020 ± 0.015 | 0.153 ± 0.052 | 0.955 ± 0.135 | 5,083 ± 1,793 | 0.764 ± 0.047 | 0.744 ± 0.015 | 0.745 ± 0.013 | 0.960 ± 0.064 |
| ISGAD d_B+ (m=10) x LEADS stage-wise, per-cluster thr. | 0.914 ± 0.116 | 0.766 ± 0.029 | 0.018 ± 0.011 | 0.028 ± 0.012 | 0.224 ± 0.081 | 0.855 ± 0.189 | 4,811 ± 1,615 | 0.750 ± 0.000 | 0.763 ± 0.024 | 0.746 ± 0.022 | 0.907 ± 0.072 |
| ISGAD d_B+ (m=10) x LEADS stage-wise, OOF thr. | 0.949 ± 0.035 | 0.776 ± 0.029 | 0.016 ± 0.012 | 0.025 ± 0.008 | 0.188 ± 0.030 | 0.921 ± 0.152 | 4,982 ± 1,639 | 0.750 ± 0.000 | 0.778 ± 0.029 | 0.747 ± 0.025 | 0.927 ± 0.059 |
| ISGAD d_B+ (m=10) x ISGAD LOF k=5, OOF thr. | 0.901 ± 0.091 | 0.763 ± 0.028 | 0.017 ± 0.016 | 0.030 ± 0.011 | 0.212 ± 0.067 | 0.900 ± 0.128 | 4,841 ± 1,448 | 0.750 ± 0.000 | 0.745 ± 0.022 | 0.736 ± 0.017 | 0.941 ± 0.060 |
| ISGAD d_B+ (m=10) x ISGAD kNN k=1, OOF thr. | 0.960 ± 0.020 | 0.785 ± 0.030 | 0.014 ± 0.011 | 0.019 ± 0.008 | 0.161 ± 0.037 | 0.937 ± 0.126 | 5,294 ± 1,790 | 0.750 ± 0.000 | 0.789 ± 0.049 | 0.759 ± 0.024 | 0.959 ± 0.044 |
| LEADS (+) d_B x LEADS stage-wise, per-cluster thr. | 0.934 ± 0.042 | 0.804 ± 0.055 | 0.013 ± 0.016 | 0.032 ± 0.021 | 0.256 ± 0.121 | 1.000 ± 0.000 | 5,614 ± 2,039 | 0.811 ± 0.109 | 0.768 ± 0.072 | 0.734 ± 0.014 | 0.997 ± 0.002 |
| LEADS (+) d_B x LEADS stage-wise, OOF thr. | 0.947 ± 0.025 | 0.802 ± 0.056 | 0.011 ± 0.009 | 0.032 ± 0.022 | 0.224 ± 0.099 | 0.989 ± 0.034 | 6,536 ± 3,421 | 0.811 ± 0.109 | 0.763 ± 0.078 | 0.735 ± 0.017 | 0.996 ± 0.003 |
| LEADS (+) d_B x ISGAD LOF k=5, OOF thr. | 0.962 ± 0.024 | 0.807 ± 0.059 | 0.007 ± 0.007 | 0.023 ± 0.016 | 0.181 ± 0.061 | 1.000 ± 0.000 | 6,208 ± 2,415 | 0.845 ± 0.098 | 0.796 ± 0.102 | 0.731 ± 0.016 | 0.996 ± 0.004 |
| LEADS (+) d_B x ISGAD kNN k=1, OOF thr. | 0.958 ± 0.025 | 0.810 ± 0.064 | 0.007 ± 0.007 | 0.021 ± 0.016 | 0.157 ± 0.048 | 0.982 ± 0.059 | 6,211 ± 2,853 | 0.812 ± 0.108 | 0.793 ± 0.106 | 0.751 ± 0.031 | 0.997 ± 0.002 |
| LEADS (M=25), ISGAD's reference set x LEADS stage-wise, per-cluster thr. | 0.962 ± 0.011 | 0.799 ± 0.049 | 0.007 ± 0.007 | 0.027 ± 0.017 | 0.236 ± 0.091 | 1.000 ± 0.000 | 6,609 ± 2,621 | 0.808 ± 0.120 | 0.746 ± 0.043 | 0.746 ± 0.024 | 0.999 ± 0.002 |
| LEADS (M=25), ISGAD's reference set x LEADS stage-wise, OOF thr. | 0.926 ± 0.083 | 0.798 ± 0.051 | 0.008 ± 0.007 | 0.027 ± 0.012 | 0.229 ± 0.035 | 0.999 ± 0.002 | 5,870 ± 2,701 | 0.808 ± 0.120 | 0.756 ± 0.045 | 0.748 ± 0.021 | 0.998 ± 0.002 |
| LEADS (M=25), ISGAD's reference set x ISGAD LOF k=5, OOF thr. | 0.963 ± 0.046 | 0.802 ± 0.065 | 0.007 ± 0.006 | 0.022 ± 0.015 | 0.186 ± 0.085 | 1.000 ± 0.001 | 6,118 ± 2,470 | 0.785 ± 0.123 | 0.784 ± 0.075 | 0.754 ± 0.037 | 0.998 ± 0.002 |
| LEADS (M=25), ISGAD's reference set x ISGAD kNN k=1, OOF thr. | 0.946 ± 0.066 | 0.812 ± 0.067 | 0.007 ± 0.006 | 0.023 ± 0.024 | 0.144 ± 0.053 | 0.999 ± 0.003 | 7,152 ± 3,359 | 0.812 ± 0.108 | 0.777 ± 0.073 | 0.762 ± 0.057 | 0.998 ± 0.002 |
| LEADS (M=25), 10 random graphs out x LEADS stage-wise, per-cluster thr. | 0.969 ± 0.010 | 0.799 ± 0.049 | 0.006 ± 0.006 | 0.020 ± 0.010 | 0.216 ± 0.079 | 1.000 ± 0.000 | 5,776 ± 1,973 | 0.795 ± 0.121 | 0.745 ± 0.044 | 0.742 ± 0.019 | 0.999 ± 0.002 |
| LEADS (M=25), 10 random graphs out x LEADS stage-wise, OOF thr. | 0.920 ± 0.085 | 0.799 ± 0.053 | 0.008 ± 0.008 | 0.021 ± 0.010 | 0.249 ± 0.089 | 0.994 ± 0.016 | 5,250 ± 2,330 | 0.795 ± 0.121 | 0.757 ± 0.048 | 0.748 ± 0.022 | 0.998 ± 0.002 |
| LEADS (M=25), 10 random graphs out x ISGAD LOF k=5, OOF thr. | 0.976 ± 0.014 | 0.801 ± 0.065 | 0.006 ± 0.009 | 0.015 ± 0.013 | 0.162 ± 0.081 | 1.000 ± 0.000 | 6,854 ± 2,644 | 0.785 ± 0.123 | 0.782 ± 0.081 | 0.751 ± 0.038 | 0.997 ± 0.004 |
| LEADS (M=25), 10 random graphs out x ISGAD kNN k=1, OOF thr. | 0.953 ± 0.046 | 0.811 ± 0.069 | 0.006 ± 0.006 | 0.013 ± 0.011 | 0.116 ± 0.043 | 1.000 ± 0.000 | 7,149 ± 2,997 | 0.812 ± 0.108 | 0.778 ± 0.078 | 0.765 ± 0.063 | 0.998 ± 0.002 |
| concat, LEADS block only x LEADS stage-wise, per-cluster thr. | 0.954 ± 0.024 | 0.800 ± 0.056 | 0.014 ± 0.019 | 0.030 ± 0.021 | 0.244 ± 0.124 | 1.000 ± 0.001 | 5,913 ± 2,719 | 0.803 ± 0.115 | 0.775 ± 0.084 | 0.733 ± 0.016 | 0.998 ± 0.003 |
| concat, LEADS block only x LEADS stage-wise, OOF thr. | 0.958 ± 0.014 | 0.798 ± 0.058 | 0.008 ± 0.008 | 0.034 ± 0.023 | 0.211 ± 0.077 | 0.986 ± 0.032 | 5,424 ± 3,104 | 0.803 ± 0.115 | 0.766 ± 0.088 | 0.735 ± 0.016 | 0.995 ± 0.008 |
| concat, LEADS block only x ISGAD LOF k=5, OOF thr. | 0.973 ± 0.011 | 0.801 ± 0.061 | 0.007 ± 0.007 | 0.021 ± 0.013 | 0.183 ± 0.048 | 1.000 ± 0.000 | 7,020 ± 3,207 | 0.842 ± 0.101 | 0.797 ± 0.103 | 0.730 ± 0.018 | 0.998 ± 0.002 |
| concat, LEADS block only x ISGAD kNN k=1, OOF thr. | 0.964 ± 0.009 | 0.811 ± 0.063 | 0.007 ± 0.006 | 0.023 ± 0.018 | 0.159 ± 0.040 | 0.978 ± 0.060 | 5,807 ± 2,780 | 0.812 ± 0.108 | 0.792 ± 0.110 | 0.752 ± 0.032 | 0.997 ± 0.004 |

Early ranking over the whole prefix curve, misses and delays per attack family (derived from summary.json and final_scores.csv):

| cell | mean prefix AUC (q >= 1,024) | median delay, misses = never | Java median delay, misses = never | drive-by median delay, misses = never | Java attacks never flagged | drive-by attacks never flagged | attacks flagged within 4,096 edges | attacks flagged within 8,192 edges | attacks flagged within 16,384 edges | attacks flagged within 32,768 edges |
|---|---|---|---|---|---|---|---|---|---|---|
| LEADS original (published detector) (LEADS's own run) | 0.577 ± 0.042 | 1 ± 0 | 1 ± 0 | 1 ± 0 | 0 ± 0 | 0 ± 0 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| LEADS stage-wise, per-cluster thr. (LEADS's own run) | 0.705 ± 0.073 | 6,674 ± 2,831 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.625 ± 0.217 | 0.627 ± 0.215 | 0.633 ± 0.212 | 1.000 ± 0.000 |
| LEADS stage-wise, OOF thr. (LEADS's own run) | 0.706 ± 0.075 | 6,362 ± 2,809 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.625 ± 0.217 | 0.651 ± 0.209 | 0.657 ± 0.206 | 0.998 ± 0.002 |
| LEADS (M=25) x LEADS stage-wise, per-cluster thr. | 0.705 ± 0.073 | 6,674 ± 2,831 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.625 ± 0.217 | 0.627 ± 0.215 | 0.633 ± 0.212 | 1.000 ± 0.000 |
| LEADS (M=25) x LEADS stage-wise, OOF thr. | 0.706 ± 0.075 | 6,362 ± 2,809 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.625 ± 0.217 | 0.651 ± 0.209 | 0.657 ± 0.206 | 0.998 ± 0.002 |
| LEADS (M=25) x ISGAD LOF k=5, OOF thr. | 0.709 ± 0.083 | 6,854 ± 2,644 | 4,520 ± 735 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.495 ± 0.354 | 0.625 ± 0.217 | 0.634 ± 0.212 | 1.000 ± 0.000 |
| LEADS (M=25) x ISGAD kNN k=1, OOF thr. | 0.714 ± 0.084 | 7,387 ± 3,233 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.625 ± 0.217 | 0.625 ± 0.217 | 0.631 ± 0.213 | 1.000 ± 0.000 |
| ISGAD d_B (m=10) x LEADS stage-wise, per-cluster thr. | 0.695 ± 0.052 | 6,229 ± 2,276 | 4,096 ± 0 | 16,935 ± 9,654 | 0 ± 0 | 1 ± 2 | 0.625 ± 0.217 | 0.627 ± 0.216 | 0.637 ± 0.210 | 0.995 ± 0.009 |
| ISGAD d_B (m=10) x LEADS stage-wise, OOF thr. | 0.693 ± 0.055 | 5,937 ± 2,270 | 4,096 ± 0 | never in 2/12 | 0 ± 0 | 16 ± 34 | 0.625 ± 0.217 | 0.640 ± 0.212 | 0.653 ± 0.205 | 0.922 ± 0.169 |
| ISGAD d_B (m=10) x ISGAD LOF k=5, OOF thr. | 0.684 ± 0.040 | 6,490 ± 2,559 | 4,096 ± 0 | never in 1/12 | 0 ± 0 | 9 ± 26 | 0.625 ± 0.217 | 0.625 ± 0.217 | 0.644 ± 0.206 | 0.953 ± 0.130 |
| ISGAD d_B (m=10) x ISGAD kNN k=1, OOF thr. | 0.697 ± 0.052 | 6,593 ± 2,941 | 4,096 ± 0 | never in 1/12 | 0 ± 0 | 9 ± 27 | 0.625 ± 0.217 | 0.625 ± 0.216 | 0.635 ± 0.211 | 0.955 ± 0.135 |
| ISGAD d_B+ (m=10) x LEADS stage-wise, per-cluster thr. | 0.660 ± 0.006 | 8,227 ± 2,285 | 4,096 ± 0 | never in 4/12 | 0 ± 0 | 29 ± 38 | 0.500 ± 0.000 | 0.503 ± 0.004 | 0.511 ± 0.009 | 0.855 ± 0.189 |
| ISGAD d_B+ (m=10) x LEADS stage-wise, OOF thr. | 0.665 ± 0.005 | 7,053 ± 1,664 | 4,096 ± 0 | never in 2/12 | 0 ± 0 | 16 ± 30 | 0.500 ± 0.000 | 0.505 ± 0.004 | 0.518 ± 0.014 | 0.921 ± 0.152 |
| ISGAD d_B+ (m=10) x ISGAD LOF k=5, OOF thr. | 0.657 ± 0.004 | 7,754 ± 1,753 | 4,096 ± 0 | never in 2/12 | 0 ± 0 | 20 ± 26 | 0.500 ± 0.000 | 0.503 ± 0.004 | 0.518 ± 0.016 | 0.900 ± 0.128 |
| ISGAD d_B+ (m=10) x ISGAD kNN k=1, OOF thr. | 0.671 ± 0.007 | 7,259 ± 1,626 | 4,096 ± 0 | never in 2/12 | 0 ± 0 | 13 ± 25 | 0.500 ± 0.000 | 0.503 ± 0.004 | 0.515 ± 0.008 | 0.937 ± 0.126 |
| LEADS (+) d_B x LEADS stage-wise, per-cluster thr. | 0.709 ± 0.074 | 5,614 ± 2,039 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.625 ± 0.217 | 0.629 ± 0.214 | 0.643 ± 0.207 | 1.000 ± 0.000 |
| LEADS (+) d_B x LEADS stage-wise, OOF thr. | 0.707 ± 0.075 | 7,110 ± 3,298 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 2 ± 7 | 0.625 ± 0.217 | 0.626 ± 0.216 | 0.631 ± 0.213 | 0.989 ± 0.034 |
| LEADS (+) d_B x ISGAD LOF k=5, OOF thr. | 0.714 ± 0.079 | 6,208 ± 2,415 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.625 ± 0.217 | 0.627 ± 0.216 | 0.631 ± 0.213 | 1.000 ± 0.000 |
| LEADS (+) d_B x ISGAD kNN k=1, OOF thr. | 0.712 ± 0.082 | 6,381 ± 2,782 | 4,096 ± 0 | 15,225 ± 8,149 | 0 ± 0 | 4 ± 12 | 0.625 ± 0.217 | 0.629 ± 0.214 | 0.636 ± 0.210 | 0.982 ± 0.059 |
| LEADS (M=25), ISGAD's reference set x LEADS stage-wise, per-cluster thr. | 0.708 ± 0.072 | 6,609 ± 2,621 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.625 ± 0.217 | 0.627 ± 0.216 | 0.633 ± 0.212 | 1.000 ± 0.000 |
| LEADS (M=25), ISGAD's reference set x LEADS stage-wise, OOF thr. | 0.708 ± 0.074 | 6,292 ± 2,551 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.625 ± 0.217 | 0.651 ± 0.209 | 0.658 ± 0.205 | 0.999 ± 0.002 |
| LEADS (M=25), ISGAD's reference set x ISGAD LOF k=5, OOF thr. | 0.709 ± 0.082 | 6,630 ± 2,629 | 4,520 ± 735 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.495 ± 0.354 | 0.625 ± 0.216 | 0.635 ± 0.211 | 1.000 ± 0.001 |
| LEADS (M=25), ISGAD's reference set x ISGAD kNN k=1, OOF thr. | 0.714 ± 0.083 | 7,387 ± 3,233 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 1 | 0.625 ± 0.217 | 0.625 ± 0.217 | 0.632 ± 0.213 | 0.999 ± 0.003 |
| LEADS (M=25), 10 random graphs out x LEADS stage-wise, per-cluster thr. | 0.706 ± 0.072 | 5,776 ± 1,973 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.625 ± 0.217 | 0.628 ± 0.215 | 0.637 ± 0.210 | 1.000 ± 0.000 |
| LEADS (M=25), 10 random graphs out x LEADS stage-wise, OOF thr. | 0.707 ± 0.075 | 5,959 ± 2,442 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 1 ± 3 | 0.625 ± 0.217 | 0.664 ± 0.204 | 0.669 ± 0.201 | 0.994 ± 0.016 |
| LEADS (M=25), 10 random graphs out x ISGAD LOF k=5, OOF thr. | 0.709 ± 0.083 | 6,854 ± 2,644 | 4,520 ± 735 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.495 ± 0.354 | 0.625 ± 0.217 | 0.632 ± 0.212 | 1.000 ± 0.000 |
| LEADS (M=25), 10 random graphs out x ISGAD kNN k=1, OOF thr. | 0.714 ± 0.084 | 7,149 ± 2,997 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.625 ± 0.217 | 0.625 ± 0.217 | 0.631 ± 0.213 | 1.000 ± 0.000 |
| concat, LEADS block only x LEADS stage-wise, per-cluster thr. | 0.708 ± 0.074 | 6,084 ± 2,663 | 4,096 ± 0 | 15,590 ± 8,583 | 0 ± 0 | 0 ± 0 | 0.625 ± 0.217 | 0.628 ± 0.215 | 0.642 ± 0.207 | 1.000 ± 0.001 |
| concat, LEADS block only x LEADS stage-wise, OOF thr. | 0.706 ± 0.076 | 7,635 ± 3,766 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 3 ± 6 | 0.625 ± 0.217 | 0.634 ± 0.213 | 0.638 ± 0.210 | 0.986 ± 0.032 |
| concat, LEADS block only x ISGAD LOF k=5, OOF thr. | 0.709 ± 0.082 | 7,020 ± 3,207 | 4,096 ± 0 | 14,918 ± 7,909 | 0 ± 0 | 0 ± 0 | 0.622 ± 0.212 | 0.627 ± 0.216 | 0.630 ± 0.214 | 1.000 ± 0.000 |
| concat, LEADS block only x ISGAD kNN k=1, OOF thr. | 0.713 ± 0.083 | 6,381 ± 2,782 | 4,096 ± 0 | 15,225 ± 8,149 | 0 ± 0 | 4 ± 12 | 0.625 ± 0.217 | 0.629 ± 0.214 | 0.636 ± 0.210 | 0.978 ± 0.060 |

End of the stream (deployed detector) and complete test graphs (each detector's own static model):

| cell | final AUC | final FPR | final FNR | BACC | F1 | AP | AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|---|---|
| LEADS original (published detector) (LEADS's own run) | 1.000 ± 0.001 | 0.028 ± 0.030 | 0.000 ± 0.000 | 0.986 ± 0.015 | 0.986 ± 0.017 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.028 ± 0.030 | 0.000 ± 0.000 |
| LEADS stage-wise, per-cluster thr. (LEADS's own run) | 0.993 ± 0.004 | 0.028 ± 0.021 | 0.124 ± 0.193 | 0.986 ± 0.015 | 0.986 ± 0.017 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.028 ± 0.030 | 0.000 ± 0.000 |
| LEADS stage-wise, OOF thr. (LEADS's own run) | 0.950 ± 0.089 | 0.031 ± 0.021 | 0.201 ± 0.238 | 0.986 ± 0.015 | 0.986 ± 0.017 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.028 ± 0.030 | 0.000 ± 0.000 |
| LEADS (M=25) x LEADS stage-wise, per-cluster thr. | 0.993 ± 0.004 | 0.028 ± 0.021 | 0.124 ± 0.193 | 0.986 ± 0.015 | 0.986 ± 0.017 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.028 ± 0.030 | 0.000 ± 0.000 |
| LEADS (M=25) x LEADS stage-wise, OOF thr. | 0.950 ± 0.089 | 0.031 ± 0.021 | 0.201 ± 0.238 | 0.986 ± 0.015 | 0.986 ± 0.017 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.028 ± 0.030 | 0.000 ± 0.000 |
| LEADS (M=25) x ISGAD LOF k=5, OOF thr. | 0.992 ± 0.016 | 0.028 ± 0.029 | 0.043 ± 0.132 | 0.989 ± 0.014 | 0.988 ± 0.016 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.021 ± 0.027 | 0.000 ± 0.000 |
| LEADS (M=25) x ISGAD kNN k=1, OOF thr. | 0.986 ± 0.037 | 0.014 ± 0.019 | 0.051 ± 0.134 | 0.992 ± 0.013 | 0.992 ± 0.014 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.009 ± 0.015 | 0.007 ± 0.025 |
| ISGAD d_B (m=10) x LEADS stage-wise, per-cluster thr. | 0.965 ± 0.038 | 0.041 ± 0.025 | 0.244 ± 0.252 | 0.979 ± 0.021 | 0.981 ± 0.022 | 0.876 ± 0.100 | 0.935 ± 0.050 | 0.042 ± 0.042 | 0.000 ± 0.000 |
| ISGAD d_B (m=10) x LEADS stage-wise, OOF thr. | 0.950 ± 0.066 | 0.045 ± 0.024 | 0.301 ± 0.302 | 0.979 ± 0.021 | 0.981 ± 0.022 | 0.876 ± 0.100 | 0.935 ± 0.050 | 0.042 ± 0.042 | 0.000 ± 0.000 |
| ISGAD d_B (m=10) x ISGAD LOF k=5, OOF thr. | 0.817 ± 0.219 | 0.045 ± 0.041 | 0.430 ± 0.340 | 0.972 ± 0.028 | 0.972 ± 0.033 | 0.984 ± 0.047 | 0.994 ± 0.015 | 0.056 ± 0.056 | 0.000 ± 0.000 |
| ISGAD d_B (m=10) x ISGAD kNN k=1, OOF thr. | 0.956 ± 0.086 | 0.040 ± 0.033 | 0.152 ± 0.218 | 0.934 ± 0.124 | 0.900 ± 0.233 | 0.966 ± 0.054 | 0.986 ± 0.018 | 0.048 ± 0.048 | 0.085 ± 0.256 |
| ISGAD d_B+ (m=10) x LEADS stage-wise, per-cluster thr. | 0.939 ± 0.127 | 0.034 ± 0.035 | 0.278 ± 0.272 | 0.870 ± 0.160 | 0.808 ± 0.263 | 0.966 ± 0.033 | 0.971 ± 0.029 | 0.029 ± 0.030 | 0.231 ± 0.319 |
| ISGAD d_B+ (m=10) x LEADS stage-wise, OOF thr. | 0.977 ± 0.039 | 0.026 ± 0.021 | 0.133 ± 0.189 | 0.870 ± 0.160 | 0.808 ± 0.263 | 0.966 ± 0.033 | 0.971 ± 0.029 | 0.029 ± 0.030 | 0.231 ± 0.319 |
| ISGAD d_B+ (m=10) x ISGAD LOF k=5, OOF thr. | 0.914 ± 0.112 | 0.040 ± 0.037 | 0.374 ± 0.356 | 0.917 ± 0.110 | 0.894 ± 0.164 | 0.973 ± 0.049 | 0.979 ± 0.031 | 0.056 ± 0.057 | 0.110 ± 0.235 |
| ISGAD d_B+ (m=10) x ISGAD kNN k=1, OOF thr. | 0.984 ± 0.028 | 0.026 ± 0.029 | 0.142 ± 0.230 | 0.943 ± 0.084 | 0.930 ± 0.111 | 0.986 ± 0.026 | 0.990 ± 0.016 | 0.034 ± 0.035 | 0.080 ± 0.178 |
| LEADS (+) d_B x LEADS stage-wise, per-cluster thr. | 0.950 ± 0.056 | 0.056 ± 0.033 | 0.234 ± 0.336 | 0.946 ± 0.074 | 0.941 ± 0.086 | 0.930 ± 0.061 | 0.961 ± 0.028 | 0.046 ± 0.039 | 0.062 ± 0.139 |
| LEADS (+) d_B x LEADS stage-wise, OOF thr. | 0.963 ± 0.036 | 0.048 ± 0.031 | 0.187 ± 0.218 | 0.946 ± 0.074 | 0.941 ± 0.086 | 0.930 ± 0.061 | 0.961 ± 0.028 | 0.046 ± 0.039 | 0.062 ± 0.139 |
| LEADS (+) d_B x ISGAD LOF k=5, OOF thr. | 0.977 ± 0.029 | 0.044 ± 0.038 | 0.164 ± 0.221 | 0.938 ± 0.126 | 0.905 ± 0.235 | 0.987 ± 0.035 | 0.995 ± 0.014 | 0.046 ± 0.061 | 0.077 ± 0.257 |
| LEADS (+) d_B x ISGAD kNN k=1, OOF thr. | 0.976 ± 0.036 | 0.036 ± 0.032 | 0.067 ± 0.169 | 0.891 ± 0.165 | 0.821 ± 0.315 | 0.960 ± 0.060 | 0.984 ± 0.022 | 0.047 ± 0.048 | 0.171 ± 0.345 |
| LEADS (M=25), ISGAD's reference set x LEADS stage-wise, per-cluster thr. | 0.984 ± 0.013 | 0.049 ± 0.045 | 0.074 ± 0.142 | 0.980 ± 0.022 | 0.981 ± 0.023 | 1.000 ± 0.001 | 0.999 ± 0.002 | 0.040 ± 0.044 | 0.000 ± 0.000 |
| LEADS (M=25), ISGAD's reference set x LEADS stage-wise, OOF thr. | 0.945 ± 0.095 | 0.039 ± 0.026 | 0.194 ± 0.230 | 0.980 ± 0.022 | 0.981 ± 0.023 | 1.000 ± 0.001 | 0.999 ± 0.002 | 0.040 ± 0.044 | 0.000 ± 0.000 |
| LEADS (M=25), ISGAD's reference set x ISGAD LOF k=5, OOF thr. | 0.980 ± 0.047 | 0.041 ± 0.045 | 0.043 ± 0.132 | 0.982 ± 0.021 | 0.981 ± 0.025 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.036 ± 0.043 | 0.000 ± 0.000 |
| LEADS (M=25), ISGAD's reference set x ISGAD kNN k=1, OOF thr. | 0.967 ± 0.077 | 0.039 ± 0.034 | 0.101 ± 0.183 | 0.979 ± 0.017 | 0.980 ± 0.019 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.033 ± 0.037 | 0.010 ± 0.023 |
| LEADS (M=25), 10 random graphs out x LEADS stage-wise, per-cluster thr. | 0.994 ± 0.006 | 0.027 ± 0.019 | 0.128 ± 0.195 | 0.984 ± 0.023 | 0.985 ± 0.024 | 0.999 ± 0.001 | 0.999 ± 0.002 | 0.031 ± 0.046 | 0.000 ± 0.000 |
| LEADS (M=25), 10 random graphs out x LEADS stage-wise, OOF thr. | 0.939 ± 0.096 | 0.028 ± 0.018 | 0.203 ± 0.240 | 0.984 ± 0.023 | 0.985 ± 0.024 | 0.999 ± 0.001 | 0.999 ± 0.002 | 0.031 ± 0.046 | 0.000 ± 0.000 |
| LEADS (M=25), 10 random graphs out x ISGAD LOF k=5, OOF thr. | 0.992 ± 0.015 | 0.032 ± 0.038 | 0.091 ± 0.202 | 0.988 ± 0.017 | 0.986 ± 0.019 | 1.000 ± 0.000 | 1.000 ± 0.000 | 0.024 ± 0.034 | 0.000 ± 0.000 |
| LEADS (M=25), 10 random graphs out x ISGAD kNN k=1, OOF thr. | 0.975 ± 0.049 | 0.019 ± 0.021 | 0.092 ± 0.178 | 0.989 ± 0.018 | 0.989 ± 0.019 | 1.000 ± 0.001 | 1.000 ± 0.001 | 0.008 ± 0.009 | 0.015 ± 0.033 |
| concat, LEADS block only x LEADS stage-wise, per-cluster thr. | 0.976 ± 0.026 | 0.056 ± 0.040 | 0.047 ± 0.131 | 0.944 ± 0.072 | 0.940 ± 0.080 | 0.938 ± 0.053 | 0.962 ± 0.028 | 0.051 ± 0.047 | 0.061 ± 0.124 |
| concat, LEADS block only x LEADS stage-wise, OOF thr. | 0.980 ± 0.017 | 0.059 ± 0.048 | 0.119 ± 0.183 | 0.944 ± 0.072 | 0.940 ± 0.080 | 0.938 ± 0.053 | 0.962 ± 0.028 | 0.051 ± 0.047 | 0.061 ± 0.124 |
| concat, LEADS block only x ISGAD LOF k=5, OOF thr. | 0.988 ± 0.013 | 0.042 ± 0.035 | 0.017 ± 0.033 | 0.959 ± 0.031 | 0.956 ± 0.037 | 0.993 ± 0.012 | 0.996 ± 0.006 | 0.045 ± 0.046 | 0.037 ± 0.067 |
| concat, LEADS block only x ISGAD kNN k=1, OOF thr. | 0.987 ± 0.014 | 0.040 ± 0.035 | 0.055 ± 0.112 | 0.903 ± 0.126 | 0.862 ± 0.237 | 0.983 ± 0.024 | 0.990 ± 0.012 | 0.037 ± 0.050 | 0.157 ± 0.268 |

## (b) Per setting, same detector: leads / leads with ISGAD's reference set / isgad-dB / isgad-dBplus


### LEADS stage-wise, per-cluster thr.

| setting | AUC (stream) L / L-eq / dB / dB+ | mean prefix AUC (q >= 1,024) L / L-eq / dB / dB+ | AUC (pre-compl.) L / L-eq / dB / dB+ | FPR (pre-compl.) L / L-eq / dB / dB+ | FPR (growing benign) L / L-eq / dB / dB+ | benign ever alarmed L / L-eq / dB / dB+ | drive-by attacks never flagged L / L-eq / dB / dB+ | median delay, misses = never L / L-eq / dB / dB+ |
|---|---|---|---|---|---|---|---|---|
| ALL_tau25 | 0.981 / 0.980 / 0.912 / 0.948 | 0.669 / 0.682 / 0.673 / 0.664 | 0.805 / 0.820 / 0.795 / 0.783 | 0.007 / 0.007 / 0.036 / 0.010 | 0.019 / 0.019 / 0.022 / 0.035 | 0.227 / 0.240 / 0.259 / 0.261 | 0 / 0 / 0 / 67 | 6,144 / 6,144 / 6,144 / 6,144 |
| ALL_tau50 | 0.973 / 0.973 / 0.949 / 0.973 | 0.676 / 0.677 / 0.681 / 0.668 | 0.798 / 0.800 / 0.821 / 0.817 | 0.000 / 0.000 / 0.020 / 0.009 | 0.015 / 0.017 / 0.017 / 0.018 | 0.136 / 0.168 / 0.204 / 0.172 | 0 / 0 / 0 / 4 | 8,936 / 8,936 / 6,919 / 11,790 |
| ALL_tau75 | 0.957 / 0.954 / 0.964 / 0.960 | 0.658 / 0.661 / 0.686 / 0.670 | 0.789 / 0.794 / 0.849 / 0.821 | 0.006 / 0.006 / 0.009 / 0.018 | 0.007 / 0.007 / 0.013 / 0.017 | 0.144 / 0.112 / 0.192 / 0.176 | 0 / 0 / 0 / 3 | 6,144 / 6,144 / 6,919 / 8,936 |
| GFC_tau25 | 0.986 / 0.963 / 0.968 / 0.925 | 0.835 / 0.839 / 0.792 / 0.662 | 0.884 / 0.883 / 0.828 / 0.751 | 0.000 / 0.010 / 0.015 / 0.024 | 0.016 / 0.068 / 0.031 / 0.033 | 0.213 / 0.378 / 0.249 / 0.271 | 0 / 0 / 0 / 2 | 2,657 / 2,657 / 2,657 / 6,144 |
| GFC_tau50 | 0.979 / 0.978 / 0.859 / 0.950 | 0.833 / 0.827 / 0.777 / 0.662 | 0.877 / 0.869 / 0.818 / 0.768 | 0.000 / 0.000 / 0.011 / 0.005 | 0.011 / 0.024 / 0.023 / 0.032 | 0.147 / 0.187 / 0.213 / 0.200 | 0 / 0 / 0 / 0 | 2,657 / 2,657 / 2,657 / 8,936 |
| GFC_tau75 | 0.973 / 0.965 / 0.931 / 0.946 | 0.825 / 0.831 / 0.782 / 0.667 | 0.866 / 0.859 / 0.832 / 0.788 | 0.000 / 0.000 / 0.000 / 0.000 | 0.027 / 0.030 / 0.014 / 0.024 | 0.187 / 0.200 / 0.213 / 0.133 | 0 / 0 / 0 / 0 | 2,657 / 2,657 / 2,657 / 7,840 |
| YDC_tau25 | 0.971 / 0.959 / 0.955 / 0.530 | 0.666 / 0.665 / 0.652 / 0.656 | 0.763 / 0.758 / 0.745 / 0.746 | 0.017 / 0.020 / 0.010 / 0.020 | 0.024 / 0.038 / 0.041 / 0.039 | 0.324 / 0.427 / 0.329 / 0.396 | 0 / 0 / 4 / 83 | 11,790 / 10,240 / 6,919 / 6,919 |
| YDC_tau50 | 0.969 / 0.965 / 0.965 / 0.939 | 0.665 / 0.660 / 0.656 / 0.651 | 0.781 / 0.775 / 0.749 / 0.737 | 0.002 / 0.006 / 0.023 / 0.017 | 0.014 / 0.019 / 0.029 / 0.024 | 0.220 / 0.240 / 0.353 / 0.227 | 0 / 0 / 4 / 88 | 8,936 / 8,936 / 8,936 / 6,144 |
| YDC_tau75 | 0.959 / 0.955 / 0.955 / 0.936 | 0.662 / 0.664 / 0.654 / 0.655 | 0.731 / 0.731 / 0.702 / 0.734 | 0.000 / 0.000 / 0.018 / 0.045 | 0.011 / 0.009 / 0.014 / 0.017 | 0.227 / 0.187 / 0.200 / 0.173 | 0 / 0 / 4 / 90 | 8,936 / 6,919 / 6,919 / 11,790 |
| YDG_tau25 | 0.967 / 0.949 / 0.967 / 0.957 | 0.667 / 0.670 / 0.664 / 0.655 | 0.784 / 0.784 / 0.782 / 0.745 | 0.018 / 0.022 / 0.046 / 0.020 | 0.024 / 0.046 / 0.054 / 0.060 | 0.284 / 0.333 / 0.364 / 0.364 | 0 / 0 / 0 / 4 | 6,144 / 6,144 / 6,144 / 11,790 |
| YDG_tau50 | 0.959 / 0.944 / 0.952 / 0.958 | 0.648 / 0.657 / 0.663 / 0.657 | 0.765 / 0.783 / 0.772 / 0.762 | 0.000 / 0.000 / 0.015 / 0.018 | 0.017 / 0.031 / 0.020 / 0.016 | 0.180 / 0.200 / 0.227 / 0.153 | 0 / 0 / 0 / 4 | 6,144 / 8,936 / 8,936 / 6,144 |
| YDG_tau75 | 0.952 / 0.953 / 0.954 / 0.940 | 0.661 / 0.669 / 0.667 / 0.656 | 0.724 / 0.729 / 0.742 / 0.738 | 0.008 / 0.008 / 0.065 / 0.027 | 0.010 / 0.011 / 0.022 / 0.018 | 0.160 / 0.160 / 0.240 / 0.160 | 0 / 0 / 0 / 4 | 8,936 / 8,936 / 8,936 / 6,144 |

### LEADS stage-wise, OOF thr.

| setting | AUC (stream) L / L-eq / dB / dB+ | mean prefix AUC (q >= 1,024) L / L-eq / dB / dB+ | AUC (pre-compl.) L / L-eq / dB / dB+ | FPR (pre-compl.) L / L-eq / dB / dB+ | FPR (growing benign) L / L-eq / dB / dB+ | benign ever alarmed L / L-eq / dB / dB+ | drive-by attacks never flagged L / L-eq / dB / dB+ | median delay, misses = never L / L-eq / dB / dB+ |
|---|---|---|---|---|---|---|---|---|
| ALL_tau25 | 0.977 / 0.978 / 0.962 / 0.948 | 0.670 / 0.671 / 0.670 / 0.674 | 0.804 / 0.807 / 0.783 / 0.815 | 0.008 / 0.010 / 0.033 / 0.000 | 0.010 / 0.016 / 0.022 / 0.015 | 0.139 / 0.229 / 0.192 / 0.155 | 1 / 1 / 0 / 80 | 8,936 / 4,944 / 6,144 / 6,144 |
| ALL_tau50 | 0.977 / 0.972 / 0.959 / 0.975 | 0.677 / 0.678 / 0.679 / 0.673 | 0.803 / 0.802 / 0.815 / 0.827 | 0.004 / 0.002 / 0.022 / 0.017 | 0.016 / 0.020 / 0.018 / 0.018 | 0.236 / 0.204 / 0.168 / 0.172 | 0 / 0 / 0 / 3 | 4,944 / 8,936 / 5,492 / 6,144 |
| ALL_tau75 | 0.928 / 0.922 / 0.952 / 0.958 | 0.653 / 0.656 / 0.685 / 0.671 | 0.780 / 0.782 / 0.836 / 0.820 | 0.014 / 0.008 / 0.008 / 0.019 | 0.014 / 0.016 / 0.013 / 0.017 | 0.264 / 0.272 / 0.144 / 0.144 | 0 / 1 / 0 / 3 | 5,492 / 5,492 / 5,492 / 6,144 |
| GFC_tau25 | 0.988 / 0.982 / 0.956 / 0.961 | 0.843 / 0.842 / 0.792 / 0.663 | 0.889 / 0.884 / 0.835 / 0.754 | 0.005 / 0.005 / 0.013 / 0.000 | 0.022 / 0.036 / 0.049 / 0.035 | 0.173 / 0.227 / 0.231 / 0.169 | 0 / 0 / 0 / 0 | 2,657 / 2,657 / 2,657 / 6,144 |
| GFC_tau50 | 0.982 / 0.981 / 0.924 / 0.965 | 0.834 / 0.833 / 0.783 / 0.665 | 0.883 / 0.878 / 0.839 / 0.775 | 0.005 / 0.005 / 0.009 / 0.007 | 0.020 / 0.039 / 0.041 / 0.033 | 0.200 / 0.227 / 0.273 / 0.200 | 0 / 0 / 0 / 0 | 2,657 / 2,657 / 2,657 / 8,936 |
| GFC_tau75 | 0.975 / 0.974 / 0.934 / 0.952 | 0.831 / 0.834 / 0.784 / 0.668 | 0.868 / 0.866 / 0.810 / 0.788 | 0.000 / 0.000 / 0.000 / 0.000 | 0.033 / 0.036 / 0.022 / 0.029 | 0.173 / 0.173 / 0.213 / 0.160 | 0 / 0 / 0 / 0 | 2,657 / 2,657 / 2,657 / 7,840 |
| YDC_tau25 | 0.759 / 0.711 / 0.775 / 0.836 | 0.665 / 0.664 / 0.643 / 0.658 | 0.770 / 0.759 / 0.719 / 0.751 | 0.020 / 0.020 / 0.014 / 0.012 | 0.014 / 0.031 / 0.042 / 0.023 | 0.200 / 0.280 / 0.302 / 0.240 | 1 / 0 / 99 / 87 | 11,790 / 8,936 / 8,936 / 6,919 |
| YDC_tau50 | 0.770 / 0.789 / 0.910 / 0.970 | 0.665 / 0.660 / 0.645 / 0.660 | 0.784 / 0.776 / 0.720 / 0.758 | 0.009 / 0.002 / 0.012 / 0.031 | 0.022 / 0.024 / 0.021 / 0.039 | 0.300 / 0.233 / 0.220 / 0.233 | 1 / 0 / 82 / 4 | 5,492 / 8,936 / 8,936 / 6,144 |
| YDC_tau75 | 0.948 / 0.912 / 0.937 / 0.957 | 0.660 / 0.662 / 0.641 / 0.661 | 0.722 / 0.723 / 0.668 / 0.741 | 0.024 / 0.012 / 0.069 / 0.027 | 0.015 / 0.011 / 0.016 / 0.019 | 0.253 / 0.227 / 0.267 / 0.173 | 1 / 1 / 5 / 4 | 6,919 / 6,919 / 8,936 / 6,144 |
| YDG_tau25 | 0.969 / 0.968 / 0.962 / 0.966 | 0.668 / 0.672 / 0.664 / 0.663 | 0.790 / 0.794 / 0.780 / 0.765 | 0.015 / 0.021 / 0.030 / 0.015 | 0.033 / 0.051 / 0.042 / 0.033 | 0.222 / 0.271 / 0.267 / 0.227 | 0 / 0 / 0 / 3 | 8,936 / 8,936 / 6,919 / 11,790 |
| YDG_tau50 | 0.948 / 0.964 / 0.967 / 0.963 | 0.650 / 0.656 / 0.664 / 0.665 | 0.770 / 0.781 / 0.773 / 0.777 | 0.000 / 0.000 / 0.015 / 0.034 | 0.031 / 0.027 / 0.020 / 0.020 | 0.227 / 0.240 / 0.200 / 0.193 | 0 / 0 / 0 / 3 | 8,936 / 5,492 / 6,919 / 6,144 |
| YDG_tau75 | 0.953 / 0.953 / 0.953 / 0.941 | 0.661 / 0.668 / 0.666 / 0.659 | 0.725 / 0.730 / 0.747 / 0.739 | 0.008 / 0.008 / 0.055 / 0.027 | 0.017 / 0.013 / 0.032 / 0.022 | 0.227 / 0.160 / 0.413 / 0.187 | 0 / 0 / 0 / 3 | 6,919 / 8,936 / 5,492 / 6,144 |

### ISGAD LOF k=5, OOF thr.

| setting | AUC (stream) L / L-eq / dB / dB+ | mean prefix AUC (q >= 1,024) L / L-eq / dB / dB+ | AUC (pre-compl.) L / L-eq / dB / dB+ | FPR (pre-compl.) L / L-eq / dB / dB+ | FPR (growing benign) L / L-eq / dB / dB+ | benign ever alarmed L / L-eq / dB / dB+ | drive-by attacks never flagged L / L-eq / dB / dB+ | median delay, misses = never L / L-eq / dB / dB+ |
|---|---|---|---|---|---|---|---|---|
| ALL_tau25 | 0.980 / 0.978 / 0.828 / 0.778 | 0.662 / 0.663 / 0.657 / 0.654 | 0.800 / 0.806 / 0.779 / 0.799 | 0.000 / 0.000 / 0.022 / 0.004 | 0.021 / 0.019 / 0.033 / 0.033 | 0.205 / 0.197 / 0.216 / 0.301 | 0 / 1 / 0 / 40 | 8,936 / 10,240 / 6,919 / 7,840 |
| ALL_tau50 | 0.979 / 0.980 / 0.920 / 0.952 | 0.682 / 0.683 / 0.660 / 0.661 | 0.812 / 0.815 / 0.771 / 0.803 | 0.004 / 0.006 / 0.017 / 0.000 | 0.016 / 0.016 / 0.010 / 0.020 | 0.136 / 0.132 / 0.116 / 0.116 | 0 / 0 / 0 / 51 | 9,785 / 5,793 / 6,919 / 7,840 |
| ALL_tau75 | 0.976 / 0.969 / 0.850 / 0.944 | 0.673 / 0.673 / 0.660 / 0.662 | 0.809 / 0.809 / 0.830 / 0.812 | 0.012 / 0.012 / 0.014 / 0.000 | 0.004 / 0.010 / 0.013 / 0.029 | 0.080 / 0.112 / 0.160 / 0.176 | 0 / 0 / 0 / 23 | 10,333 / 10,333 / 7,840 / 7,840 |
| GFC_tau25 | 0.990 / 0.988 / 0.916 / 0.800 | 0.847 / 0.845 / 0.753 / 0.660 | 0.900 / 0.897 / 0.799 / 0.745 | 0.004 / 0.008 / 0.009 / 0.035 | 0.025 / 0.034 / 0.049 / 0.042 | 0.218 / 0.218 / 0.227 / 0.271 | 0 / 0 / 0 / 0 | 2,657 / 2,657 / 2,657 / 6,144 |
| GFC_tau50 | 0.987 / 0.988 / 0.696 / 0.963 | 0.851 / 0.850 / 0.753 / 0.662 | 0.912 / 0.913 / 0.819 / 0.771 | 0.000 / 0.000 / 0.006 / 0.004 | 0.016 / 0.027 / 0.031 / 0.018 | 0.147 / 0.220 / 0.200 / 0.147 | 0 / 0 / 0 / 0 | 2,657 / 2,657 / 2,657 / 8,936 |
| GFC_tau75 | 0.987 / 0.985 / 0.696 / 0.931 | 0.855 / 0.855 / 0.755 / 0.661 | 0.899 / 0.899 / 0.812 / 0.760 | 0.000 / 0.000 / 0.000 / 0.011 | 0.009 / 0.020 / 0.021 / 0.041 | 0.107 / 0.107 / 0.200 / 0.187 | 0 / 0 / 0 / 0 | 2,657 / 2,657 / 2,657 / 6,144 |
| YDC_tau25 | 0.935 / 0.814 / 0.266 / 0.681 | 0.653 / 0.654 / 0.663 / 0.654 | 0.758 / 0.754 / 0.763 / 0.732 | 0.013 / 0.013 / 0.016 / 0.022 | 0.008 / 0.045 / 0.052 / 0.047 | 0.169 / 0.316 / 0.284 / 0.338 | 0 / 0 / 94 / 81 | 8,936 / 8,936 / 7,840 / 6,144 |
| YDC_tau50 | 0.985 / 0.985 / 0.760 / 0.965 | 0.658 / 0.658 / 0.655 / 0.652 | 0.762 / 0.764 / 0.764 / 0.740 | 0.005 / 0.005 / 0.009 / 0.028 | 0.004 / 0.010 / 0.020 / 0.024 | 0.113 / 0.160 / 0.200 / 0.267 | 0 / 0 / 16 / 4 | 6,919 / 6,919 / 7,840 / 6,144 |
| YDC_tau75 | 0.976 / 0.976 / 0.915 / 0.945 | 0.663 / 0.662 / 0.665 / 0.651 | 0.720 / 0.721 / 0.728 / 0.736 | 0.000 / 0.000 / 0.036 / 0.000 | 0.004 / 0.005 / 0.012 / 0.021 | 0.107 / 0.107 / 0.187 / 0.147 | 0 / 0 / 2 / 36 | 6,919 / 6,919 / 11,790 / 10,240 |
| YDG_tau25 | 0.974 / 0.964 / 0.961 / 0.913 | 0.638 / 0.638 / 0.660 / 0.652 | 0.749 / 0.746 / 0.761 / 0.726 | 0.017 / 0.021 / 0.050 / 0.029 | 0.039 / 0.056 / 0.058 / 0.046 | 0.271 / 0.382 / 0.356 / 0.240 | 0 / 0 / 0 / 3 | 6,919 / 6,919 / 6,919 / 11,790 |
| YDG_tau50 | 0.975 / 0.972 / 0.981 / 0.980 | 0.658 / 0.659 / 0.666 / 0.660 | 0.776 / 0.777 / 0.790 / 0.759 | 0.000 / 0.005 / 0.029 / 0.024 | 0.005 / 0.005 / 0.010 / 0.016 | 0.087 / 0.107 / 0.133 / 0.167 | 0 / 0 / 0 / 1 | 7,768 / 7,768 / 6,919 / 6,144 |
| YDG_tau75 | 0.962 / 0.961 / 0.964 / 0.964 | 0.662 / 0.662 / 0.663 / 0.659 | 0.721 / 0.722 / 0.733 / 0.771 | 0.008 / 0.008 / 0.040 / 0.050 | 0.014 / 0.014 / 0.017 / 0.018 | 0.173 / 0.173 / 0.187 / 0.187 | 0 / 0 / 0 / 1 | 7,768 / 7,768 / 6,919 / 7,840 |

### ISGAD kNN k=1, OOF thr.

| setting | AUC (stream) L / L-eq / dB / dB+ | mean prefix AUC (q >= 1,024) L / L-eq / dB / dB+ | AUC (pre-compl.) L / L-eq / dB / dB+ | FPR (pre-compl.) L / L-eq / dB / dB+ | FPR (growing benign) L / L-eq / dB / dB+ | benign ever alarmed L / L-eq / dB / dB+ | drive-by attacks never flagged L / L-eq / dB / dB+ | median delay, misses = never L / L-eq / dB / dB+ |
|---|---|---|---|---|---|---|---|---|
| ALL_tau25 | 0.982 / 0.964 / 0.947 / 0.946 | 0.672 / 0.673 / 0.672 / 0.682 | 0.818 / 0.824 / 0.781 / 0.834 | 0.002 / 0.002 / 0.026 / 0.005 | 0.007 / 0.022 / 0.018 / 0.018 | 0.088 / 0.157 / 0.160 / 0.128 | 0 / 2 / 0 / 75 | 6,919 / 6,919 / 6,144 / 6,144 |
| ALL_tau50 | 0.975 / 0.975 / 0.979 / 0.983 | 0.671 / 0.671 / 0.674 / 0.676 | 0.805 / 0.808 / 0.776 / 0.818 | 0.000 / 0.000 / 0.014 / 0.005 | 0.007 / 0.008 / 0.011 / 0.007 | 0.080 / 0.084 / 0.096 / 0.116 | 0 / 0 / 0 / 3 | 8,936 / 8,936 / 6,919 / 6,144 |
| ALL_tau75 | 0.969 / 0.957 / 0.967 / 0.970 | 0.665 / 0.665 / 0.675 / 0.684 | 0.808 / 0.806 / 0.835 / 0.836 | 0.013 / 0.013 / 0.012 / 0.009 | 0.006 / 0.008 / 0.008 / 0.013 | 0.088 / 0.096 / 0.104 / 0.128 | 0 / 0 / 0 / 1 | 6,919 / 6,919 / 6,919 / 6,144 |
| GFC_tau25 | 0.987 / 0.972 / 0.924 / 0.963 | 0.861 / 0.858 / 0.791 / 0.662 | 0.921 / 0.913 / 0.844 / 0.749 | 0.009 / 0.009 / 0.005 / 0.037 | 0.025 / 0.084 / 0.043 / 0.032 | 0.164 / 0.213 / 0.173 / 0.218 | 0 / 0 / 0 / 0 | 2,657 / 2,657 / 2,657 / 8,936 |
| GFC_tau50 | 0.985 / 0.981 / 0.918 / 0.966 | 0.859 / 0.858 / 0.783 / 0.660 | 0.920 / 0.919 / 0.853 / 0.778 | 0.006 / 0.006 / 0.005 / 0.003 | 0.019 / 0.023 / 0.025 / 0.031 | 0.147 / 0.153 / 0.127 / 0.200 | 0 / 0 / 0 / 0 | 2,657 / 2,657 / 2,657 / 7,840 |
| GFC_tau75 | 0.982 / 0.972 / 0.966 / 0.953 | 0.855 / 0.855 / 0.785 / 0.666 | 0.909 / 0.911 / 0.817 / 0.763 | 0.008 / 0.008 / 0.016 / 0.000 | 0.011 / 0.012 / 0.015 / 0.022 | 0.120 / 0.133 / 0.120 / 0.133 | 0 / 0 / 0 / 0 | 2,657 / 2,657 / 2,657 / 7,840 |
| YDC_tau25 | 0.868 / 0.730 / 0.718 / 0.902 | 0.664 / 0.665 / 0.659 / 0.668 | 0.771 / 0.774 / 0.735 / 0.768 | 0.016 / 0.014 / 0.014 / 0.023 | 0.010 / 0.059 / 0.045 / 0.015 | 0.133 / 0.240 / 0.258 / 0.178 | 0 / 0 / 98 / 62 | 10,240 / 10,240 / 7,840 / 6,144 |
| YDC_tau50 | 0.978 / 0.951 / 0.974 / 0.978 | 0.664 / 0.663 / 0.659 / 0.663 | 0.782 / 0.781 / 0.756 / 0.760 | 0.000 / 0.000 / 0.024 / 0.013 | 0.006 / 0.008 / 0.011 / 0.015 | 0.147 / 0.140 / 0.167 / 0.153 | 0 / 0 / 5 / 4 | 6,919 / 6,919 / 8,936 / 6,919 |
| YDC_tau75 | 0.967 / 0.967 / 0.964 / 0.968 | 0.662 / 0.662 / 0.662 / 0.667 | 0.712 / 0.715 / 0.705 / 0.754 | 0.008 / 0.008 / 0.016 / 0.027 | 0.004 / 0.004 / 0.005 / 0.019 | 0.080 / 0.093 / 0.120 / 0.187 | 0 / 0 / 4 / 3 | 6,919 / 6,919 / 13,633 / 6,919 |
| YDG_tau25 | 0.967 / 0.967 / 0.967 / 0.969 | 0.663 / 0.665 / 0.665 / 0.673 | 0.785 / 0.787 / 0.770 / 0.788 | 0.020 / 0.020 / 0.049 / 0.010 | 0.034 / 0.036 / 0.044 / 0.030 | 0.196 / 0.227 / 0.249 / 0.213 | 0 / 0 / 0 / 3 | 10,240 / 10,240 / 6,919 / 11,790 |
| YDG_tau50 | 0.964 / 0.966 / 0.970 / 0.972 | 0.665 / 0.664 / 0.667 / 0.674 | 0.778 / 0.778 / 0.779 / 0.800 | 0.000 / 0.000 / 0.010 / 0.015 | 0.008 / 0.007 / 0.007 / 0.007 | 0.087 / 0.100 / 0.100 / 0.107 | 0 / 0 / 0 / 1 | 11,790 / 11,790 / 6,919 / 6,144 |
| YDG_tau75 | 0.952 / 0.952 / 0.956 / 0.956 | 0.664 / 0.664 / 0.667 / 0.673 | 0.720 / 0.723 / 0.752 / 0.766 | 0.000 / 0.000 / 0.018 / 0.027 | 0.008 / 0.008 / 0.014 / 0.020 | 0.107 / 0.093 / 0.160 / 0.173 | 0 / 0 / 0 / 0 | 11,790 / 11,790 / 6,919 / 6,144 |

## (c) Paired comparisons over the 12 settings

B minus A per setting; W/T/L counted for B in the direction of the metric (higher AUC / attacks flagged, lower FPR / alarms / misses / delay); ties are exact equality; a delay 'never' is larger than every finite delay. p = exact two-sided Wilcoxon signed-rank test on the non-zero differences (all 2^n sign assignments, mid-ranks), with n, the number of non-zero differences, in brackets. The 12 settings share graphs (the 200 attacks are in every test set, the sub-datasets overlap, the training sets of the three tau are nested, and GFC / YDC / YDG at the same tau put the same attack graphs in the first group), so the p-values are descriptive only.


### Reference-set controls: the same LEADS vectors with other graphs left out of the reference sets (B) against all training graphs (A)

| comparison | metric | A | B | mean B - A | median B - A | W/T/L (B) | p (n non-zero) |
|---|---|---|---|---|---|---|---|
| leads-eqref vs leads, leads-cluster | AUC (stream) | 0.969 | 0.962 | -0.0074 | -0.0035 | 1/0/11 | 0.001 (12) |
| leads-eqref vs leads, leads-cluster | AUC (pre-compl.) | 0.797 | 0.799 | +0.0013 | +0.0001 | 7/0/5 | 0.850 (12) |
| leads-eqref vs leads, leads-cluster | FPR (pre-compl.) | 0.005 | 0.007 | +0.0016 | +0.0000 | 0/8/4 | 0.125 (4) |
| leads-eqref vs leads, leads-cluster | FPR (growing benign) | 0.016 | 0.027 | +0.0105 | +0.0044 | 1/0/11 | 0.003 (12) |
| leads-eqref vs leads, leads-cluster | benign ever alarmed | 0.204 | 0.236 | +0.0319 | +0.0200 | 2/1/9 | 0.063 (11) |
| leads-eqref vs leads, leads-cluster | attacks detected | 1.000 | 1.000 | +0.0000 | +0.0000 | 0/12/0 | - |
| leads-eqref vs leads, leads-cluster | AUC | 1.000 | 0.999 | -0.0001 | +0.0000 | 1/9/2 | 0.750 (3) |
| leads-eqref vs leads, leads-oof | AUC (stream) | 0.931 | 0.926 | -0.0055 | -0.0013 | 3/0/9 | 0.266 (12) |
| leads-eqref vs leads, leads-oof | AUC (pre-compl.) | 0.799 | 0.798 | -0.0006 | -0.0001 | 6/0/6 | 0.850 (12) |
| leads-eqref vs leads, leads-oof | FPR (pre-compl.) | 0.009 | 0.008 | -0.0015 | +0.0000 | 4/6/2 | 0.438 (6) |
| leads-eqref vs leads, leads-oof | FPR (growing benign) | 0.021 | 0.027 | +0.0060 | +0.0030 | 3/0/9 | 0.110 (12) |
| leads-eqref vs leads, leads-oof | benign ever alarmed | 0.218 | 0.229 | +0.0107 | +0.0107 | 4/1/7 | 0.561 (11) |
| leads-eqref vs leads, leads-oof | attacks detected | 0.998 | 0.999 | +0.0004 | +0.0000 | 2/9/1 | 1.000 (3) |
| leads-eqref vs leads, leads-oof | AUC | 1.000 | 0.999 | -0.0001 | +0.0000 | 1/9/2 | 0.750 (3) |
| leads-eqref vs leads, lof-k5 | AUC (stream) | 0.976 | 0.963 | -0.0123 | -0.0017 | 2/0/10 | 0.005 (12) |
| leads-eqref vs leads, lof-k5 | AUC (pre-compl.) | 0.801 | 0.802 | +0.0004 | +0.0009 | 7/0/5 | 0.519 (12) |
| leads-eqref vs leads, lof-k5 | FPR (pre-compl.) | 0.005 | 0.007 | +0.0013 | +0.0000 | 0/8/4 | 0.125 (4) |
| leads-eqref vs leads, lof-k5 | FPR (growing benign) | 0.014 | 0.022 | +0.0081 | +0.0060 | 2/1/9 | 0.010 (11) |
| leads-eqref vs leads, lof-k5 | benign ever alarmed | 0.151 | 0.186 | +0.0348 | +0.0100 | 2/4/6 | 0.039 (8) |
| leads-eqref vs leads, lof-k5 | attacks detected | 1.000 | 1.000 | -0.0004 | +0.0000 | 0/11/1 | 1.000 (1) |
| leads-eqref vs leads, lof-k5 | AUC | 1.000 | 1.000 | +0.0001 | +0.0000 | 2/7/3 | 0.750 (5) |
| leads-eqref vs leads, knn-k1 | AUC (stream) | 0.965 | 0.946 | -0.0185 | -0.0070 | 3/0/9 | 0.021 (12) |
| leads-eqref vs leads, knn-k1 | AUC (pre-compl.) | 0.811 | 0.812 | +0.0009 | +0.0020 | 8/0/4 | 0.233 (12) |
| leads-eqref vs leads, knn-k1 | FPR (pre-compl.) | 0.007 | 0.007 | -0.0002 | +0.0000 | 1/11/0 | 1.000 (1) |
| leads-eqref vs leads, knn-k1 | FPR (growing benign) | 0.012 | 0.023 | +0.0113 | +0.0016 | 1/0/11 | 0.002 (12) |
| leads-eqref vs leads, knn-k1 | benign ever alarmed | 0.120 | 0.144 | +0.0246 | +0.0133 | 2/0/10 | 0.016 (12) |
| leads-eqref vs leads, knn-k1 | attacks detected | 1.000 | 0.999 | -0.0008 | +0.0000 | 0/11/1 | 1.000 (1) |
| leads-eqref vs leads, knn-k1 | AUC | 1.000 | 1.000 | +0.0002 | +0.0000 | 2/9/1 | 0.750 (3) |
| leads-randref vs leads, leads-cluster | AUC (stream) | 0.969 | 0.969 | +0.0001 | -0.0006 | 4/0/8 | 0.622 (12) |
| leads-randref vs leads, leads-cluster | AUC (pre-compl.) | 0.797 | 0.799 | +0.0015 | -0.0001 | 6/0/6 | 0.850 (12) |
| leads-randref vs leads, leads-cluster | FPR (pre-compl.) | 0.005 | 0.006 | +0.0008 | +0.0000 | 1/9/2 | 0.500 (3) |
| leads-randref vs leads, leads-cluster | FPR (growing benign) | 0.016 | 0.020 | +0.0037 | +0.0010 | 3/0/9 | 0.034 (12) |
| leads-randref vs leads, leads-cluster | benign ever alarmed | 0.204 | 0.216 | +0.0115 | +0.0000 | 3/4/5 | 0.461 (8) |
| leads-randref vs leads, leads-cluster | attacks detected | 1.000 | 1.000 | +0.0000 | +0.0000 | 0/12/0 | - |
| leads-randref vs leads, leads-cluster | AUC | 1.000 | 0.999 | -0.0003 | +0.0000 | 1/9/2 | 0.500 (3) |
| leads-randref vs leads, leads-oof | AUC (stream) | 0.931 | 0.920 | -0.0110 | -0.0005 | 4/0/8 | 0.519 (12) |
| leads-randref vs leads, leads-oof | AUC (pre-compl.) | 0.799 | 0.799 | -0.0003 | -0.0009 | 4/0/8 | 0.733 (12) |
| leads-randref vs leads, leads-oof | FPR (pre-compl.) | 0.009 | 0.008 | -0.0018 | -0.0003 | 6/4/2 | 0.383 (8) |
| leads-randref vs leads, leads-oof | FPR (growing benign) | 0.021 | 0.021 | +0.0006 | -0.0001 | 6/0/6 | 0.850 (12) |
| leads-randref vs leads, leads-oof | benign ever alarmed | 0.218 | 0.249 | +0.0313 | -0.0022 | 6/1/5 | 0.520 (11) |
| leads-randref vs leads, leads-oof | attacks detected | 0.998 | 0.994 | -0.0042 | +0.0000 | 1/10/1 | 1.000 (2) |
| leads-randref vs leads, leads-oof | AUC | 1.000 | 0.999 | -0.0003 | +0.0000 | 1/9/2 | 0.500 (3) |
| leads-randref vs leads, lof-k5 | AUC (stream) | 0.976 | 0.976 | +0.0002 | +0.0004 | 7/0/5 | 0.380 (12) |
| leads-randref vs leads, lof-k5 | AUC (pre-compl.) | 0.801 | 0.801 | -0.0005 | -0.0010 | 5/0/7 | 0.569 (12) |
| leads-randref vs leads, lof-k5 | FPR (pre-compl.) | 0.005 | 0.006 | +0.0005 | +0.0000 | 2/8/2 | 1.000 (4) |
| leads-randref vs leads, lof-k5 | FPR (growing benign) | 0.014 | 0.015 | +0.0014 | +0.0005 | 4/0/8 | 0.470 (12) |
| leads-randref vs leads, lof-k5 | benign ever alarmed | 0.151 | 0.162 | +0.0114 | +0.0027 | 3/3/6 | 0.555 (9) |
| leads-randref vs leads, lof-k5 | attacks detected | 1.000 | 1.000 | +0.0000 | +0.0000 | 0/12/0 | - |
| leads-randref vs leads, lof-k5 | AUC | 1.000 | 1.000 | +0.0001 | +0.0000 | 3/8/1 | 0.375 (4) |
| leads-randref vs leads, knn-k1 | AUC (stream) | 0.965 | 0.953 | -0.0120 | -0.0004 | 4/0/8 | 0.129 (12) |
| leads-randref vs leads, knn-k1 | AUC (pre-compl.) | 0.811 | 0.811 | +0.0000 | -0.0000 | 6/0/6 | 0.910 (12) |
| leads-randref vs leads, knn-k1 | FPR (pre-compl.) | 0.007 | 0.006 | -0.0010 | +0.0000 | 3/9/0 | 0.250 (3) |
| leads-randref vs leads, knn-k1 | FPR (growing benign) | 0.012 | 0.013 | +0.0009 | +0.0003 | 4/2/6 | 0.375 (10) |
| leads-randref vs leads, knn-k1 | benign ever alarmed | 0.120 | 0.116 | -0.0034 | +0.0000 | 4/3/5 | 0.844 (9) |
| leads-randref vs leads, knn-k1 | attacks detected | 1.000 | 1.000 | +0.0000 | +0.0000 | 0/12/0 | - |
| leads-randref vs leads, knn-k1 | AUC | 1.000 | 1.000 | -0.0000 | +0.0000 | 0/10/2 | 0.500 (2) |

### Same detector, as run: A = leads (all training graphs), B = ISGAD representation (ISGAD's 10 prototype graphs left out)

| comparison | metric | A | B | mean B - A | median B - A | W/T/L (B) | p (n non-zero) |
|---|---|---|---|---|---|---|---|
| isgad-dB vs leads, leads-cluster | AUC (stream) | 0.969 | 0.944 | -0.0247 | -0.0117 | 2/0/10 | 0.009 (12) |
| isgad-dB vs leads, leads-cluster | mean prefix AUC (q >= 1,024) | 0.705 | 0.695 | -0.0100 | -0.0057 | 5/0/7 | 0.339 (12) |
| isgad-dB vs leads, leads-cluster | AUC (pre-compl.) | 0.797 | 0.786 | -0.0111 | -0.0140 | 4/0/8 | 0.266 (12) |
| isgad-dB vs leads, leads-cluster | FPR (pre-compl.) | 0.005 | 0.022 | +0.0173 | +0.0165 | 1/1/10 | 0.003 (11) |
| isgad-dB vs leads, leads-cluster | FPR (growing benign) | 0.016 | 0.025 | +0.0089 | +0.0087 | 1/0/11 | 0.009 (12) |
| isgad-dB vs leads, leads-cluster | benign ever alarmed | 0.204 | 0.254 | +0.0496 | +0.0473 | 1/0/11 | 0.001 (12) |
| isgad-dB vs leads, leads-cluster | attacks detected | 1.000 | 0.995 | -0.0050 | +0.0000 | 0/9/3 | 0.250 (3) |
| isgad-dB vs leads, leads-cluster | median delay, misses = never | 6,674 | 6,229 | -445 | +0 | 3/7/2 | 0.625 (5) |
| isgad-dB vs leads, leads-cluster | AUC@9.7k | 0.733 | 0.762 | +0.0285 | +0.0394 | 9/0/3 | 0.151 (12) |
| isgad-dB vs leads, leads-cluster | final AUC | 0.993 | 0.965 | -0.0282 | -0.0123 | 3/0/9 | 0.012 (12) |
| isgad-dB vs leads, leads-cluster | AUC | 1.000 | 0.935 | -0.0645 | -0.0683 | 0/0/12 | 0.000 (12) |
| isgad-dBplus vs leads, leads-cluster | AUC (stream) | 0.969 | 0.914 | -0.0554 | -0.0250 | 1/0/11 | 0.002 (12) |
| isgad-dBplus vs leads, leads-cluster | mean prefix AUC (q >= 1,024) | 0.705 | 0.660 | -0.0451 | -0.0093 | 2/0/10 | 0.042 (12) |
| isgad-dBplus vs leads, leads-cluster | AUC (pre-compl.) | 0.797 | 0.766 | -0.0315 | -0.0195 | 4/0/8 | 0.077 (12) |
| isgad-dBplus vs leads, leads-cluster | FPR (pre-compl.) | 0.005 | 0.018 | +0.0129 | +0.0107 | 0/1/11 | 0.001 (11) |
| isgad-dBplus vs leads, leads-cluster | FPR (growing benign) | 0.016 | 0.028 | +0.0116 | +0.0102 | 2/0/10 | 0.002 (12) |
| isgad-dBplus vs leads, leads-cluster | benign ever alarmed | 0.204 | 0.224 | +0.0199 | +0.0333 | 3/1/8 | 0.127 (11) |
| isgad-dBplus vs leads, leads-cluster | attacks detected | 1.000 | 0.855 | -0.1454 | -0.0200 | 0/2/10 | 0.002 (10) |
| isgad-dBplus vs leads, leads-cluster | median delay, misses = never | 6,674 | 8,227 | +1,553 | +2,823 | 3/2/7 | 0.104 (10) |
| isgad-dBplus vs leads, leads-cluster | AUC@9.7k | 0.733 | 0.763 | +0.0293 | +0.0471 | 9/0/3 | 0.151 (12) |
| isgad-dBplus vs leads, leads-cluster | final AUC | 0.993 | 0.939 | -0.0546 | -0.0118 | 2/0/10 | 0.005 (12) |
| isgad-dBplus vs leads, leads-cluster | AUC | 1.000 | 0.971 | -0.0286 | -0.0160 | 0/3/9 | 0.004 (9) |
| concat vs leads, leads-cluster | AUC (stream) | 0.969 | 0.934 | -0.0351 | -0.0093 | 5/0/7 | 0.129 (12) |
| concat vs leads, leads-cluster | mean prefix AUC (q >= 1,024) | 0.705 | 0.709 | +0.0032 | +0.0034 | 8/0/4 | 0.470 (12) |
| concat vs leads, leads-cluster | AUC (pre-compl.) | 0.797 | 0.804 | +0.0068 | +0.0081 | 8/0/4 | 0.233 (12) |
| concat vs leads, leads-cluster | FPR (pre-compl.) | 0.005 | 0.013 | +0.0076 | +0.0016 | 3/3/6 | 0.129 (9) |
| concat vs leads, leads-cluster | FPR (growing benign) | 0.016 | 0.032 | +0.0163 | +0.0124 | 2/0/10 | 0.005 (12) |
| concat vs leads, leads-cluster | benign ever alarmed | 0.204 | 0.256 | +0.0522 | +0.0236 | 5/0/7 | 0.146 (12) |
| concat vs leads, leads-cluster | attacks detected | 1.000 | 1.000 | +0.0000 | +0.0000 | 0/12/0 | - |
| concat vs leads, leads-cluster | median delay, misses = never | 6,674 | 5,614 | -1,060 | +0 | 4/7/1 | 0.125 (5) |
| concat vs leads, leads-cluster | AUC@9.7k | 0.733 | 0.768 | +0.0353 | +0.0313 | 8/0/4 | 0.077 (12) |
| concat vs leads, leads-cluster | final AUC | 0.993 | 0.950 | -0.0431 | -0.0152 | 6/0/6 | 0.176 (12) |
| concat vs leads, leads-cluster | AUC | 1.000 | 0.961 | -0.0381 | -0.0395 | 0/2/10 | 0.002 (10) |
| isgad-dB vs leads, leads-oof | AUC (stream) | 0.931 | 0.932 | +0.0013 | -0.0087 | 5/0/7 | 0.677 (12) |
| isgad-dB vs leads, leads-oof | mean prefix AUC (q >= 1,024) | 0.706 | 0.693 | -0.0135 | -0.0121 | 4/0/8 | 0.151 (12) |
| isgad-dB vs leads, leads-oof | AUC (pre-compl.) | 0.799 | 0.777 | -0.0219 | -0.0328 | 4/0/8 | 0.129 (12) |
| isgad-dB vs leads, leads-oof | FPR (pre-compl.) | 0.009 | 0.023 | +0.0142 | +0.0113 | 2/1/9 | 0.019 (11) |
| isgad-dB vs leads, leads-oof | FPR (growing benign) | 0.021 | 0.028 | +0.0075 | +0.0055 | 4/0/8 | 0.092 (12) |
| isgad-dB vs leads, leads-oof | benign ever alarmed | 0.218 | 0.241 | +0.0230 | +0.0422 | 4/0/8 | 0.470 (12) |
| isgad-dB vs leads, leads-oof | attacks detected | 0.998 | 0.922 | -0.0758 | +0.0000 | 1/8/3 | 0.250 (4) |
| isgad-dB vs leads, leads-oof | median delay, misses = never | 6,362 | 5,937 | -425 | +0 | 5/4/3 | 0.547 (8) |
| isgad-dB vs leads, leads-oof | AUC@9.7k | 0.751 | 0.751 | -0.0009 | +0.0129 | 8/0/4 | 0.791 (12) |
| isgad-dB vs leads, leads-oof | final AUC | 0.950 | 0.950 | +0.0006 | -0.0105 | 5/0/7 | 0.470 (12) |
| isgad-dB vs leads, leads-oof | AUC | 1.000 | 0.935 | -0.0645 | -0.0683 | 0/0/12 | 0.000 (12) |
| isgad-dBplus vs leads, leads-oof | AUC (stream) | 0.931 | 0.949 | +0.0184 | -0.0017 | 5/0/7 | 0.910 (12) |
| isgad-dBplus vs leads, leads-oof | mean prefix AUC (q >= 1,024) | 0.706 | 0.665 | -0.0415 | -0.0044 | 4/0/8 | 0.204 (12) |
| isgad-dBplus vs leads, leads-oof | AUC (pre-compl.) | 0.799 | 0.776 | -0.0230 | -0.0058 | 6/0/6 | 0.339 (12) |
| isgad-dBplus vs leads, leads-oof | FPR (pre-compl.) | 0.009 | 0.016 | +0.0064 | +0.0027 | 4/1/7 | 0.206 (11) |
| isgad-dBplus vs leads, leads-oof | FPR (growing benign) | 0.021 | 0.025 | +0.0047 | +0.0046 | 2/0/10 | 0.042 (12) |
| isgad-dBplus vs leads, leads-oof | benign ever alarmed | 0.218 | 0.188 | -0.0301 | -0.0233 | 8/1/3 | 0.064 (11) |
| isgad-dBplus vs leads, leads-oof | attacks detected | 0.998 | 0.921 | -0.0775 | -0.0150 | 0/3/9 | 0.004 (9) |
| isgad-dBplus vs leads, leads-oof | median delay, misses = never | 6,362 | 7,053 | +692 | +652 | 5/0/7 | 0.505 (12) |
| isgad-dBplus vs leads, leads-oof | AUC@9.7k | 0.751 | 0.778 | +0.0270 | +0.0633 | 9/0/3 | 0.339 (12) |
| isgad-dBplus vs leads, leads-oof | final AUC | 0.950 | 0.977 | +0.0273 | -0.0025 | 5/0/7 | 0.622 (12) |
| isgad-dBplus vs leads, leads-oof | AUC | 1.000 | 0.971 | -0.0286 | -0.0160 | 0/3/9 | 0.004 (9) |
| concat vs leads, leads-oof | AUC (stream) | 0.931 | 0.947 | +0.0161 | -0.0003 | 6/0/6 | 0.970 (12) |
| concat vs leads, leads-oof | mean prefix AUC (q >= 1,024) | 0.706 | 0.707 | +0.0006 | +0.0005 | 6/0/6 | 0.910 (12) |
| concat vs leads, leads-oof | AUC (pre-compl.) | 0.799 | 0.802 | +0.0027 | +0.0051 | 7/0/5 | 0.677 (12) |
| concat vs leads, leads-oof | FPR (pre-compl.) | 0.009 | 0.011 | +0.0021 | +0.0008 | 3/2/7 | 0.557 (10) |
| concat vs leads, leads-oof | FPR (growing benign) | 0.021 | 0.032 | +0.0115 | +0.0065 | 4/0/8 | 0.110 (12) |
| concat vs leads, leads-oof | benign ever alarmed | 0.218 | 0.224 | +0.0065 | -0.0067 | 6/0/6 | 0.867 (12) |
| concat vs leads, leads-oof | attacks detected | 0.998 | 0.989 | -0.0096 | +0.0000 | 2/8/2 | 1.000 (4) |
| concat vs leads, leads-oof | median delay, misses = never | 6,362 | 7,110 | +749 | +0 | 2/5/5 | 0.359 (7) |
| concat vs leads, leads-oof | AUC@9.7k | 0.751 | 0.763 | +0.0116 | -0.0008 | 6/0/6 | 0.791 (12) |
| concat vs leads, leads-oof | final AUC | 0.950 | 0.963 | +0.0133 | +0.0025 | 7/0/5 | 0.970 (12) |
| concat vs leads, leads-oof | AUC | 1.000 | 0.961 | -0.0381 | -0.0395 | 0/2/10 | 0.002 (10) |
| isgad-dB vs leads, lof-k5 | AUC (stream) | 0.976 | 0.813 | -0.1629 | -0.1004 | 2/0/10 | 0.002 (12) |
| isgad-dB vs leads, lof-k5 | mean prefix AUC (q >= 1,024) | 0.709 | 0.684 | -0.0244 | -0.0038 | 5/0/7 | 0.233 (12) |
| isgad-dB vs leads, lof-k5 | AUC (pre-compl.) | 0.801 | 0.779 | -0.0224 | +0.0039 | 7/0/5 | 0.424 (12) |
| isgad-dB vs leads, lof-k5 | FPR (pre-compl.) | 0.005 | 0.021 | +0.0154 | +0.0092 | 0/1/11 | 0.001 (11) |
| isgad-dB vs leads, lof-k5 | FPR (growing benign) | 0.014 | 0.027 | +0.0134 | +0.0120 | 1/0/11 | 0.002 (12) |
| isgad-dB vs leads, lof-k5 | benign ever alarmed | 0.151 | 0.205 | +0.0544 | +0.0667 | 1/0/11 | 0.003 (12) |
| isgad-dB vs leads, lof-k5 | attacks detected | 1.000 | 0.953 | -0.0467 | +0.0000 | 0/9/3 | 0.250 (3) |
| isgad-dB vs leads, lof-k5 | median delay, misses = never | 6,854 | 6,490 | -365 | -424 | 6/4/2 | 0.367 (8) |
| isgad-dB vs leads, lof-k5 | AUC@9.7k | 0.787 | 0.741 | -0.0456 | -0.0048 | 6/0/6 | 0.339 (12) |
| isgad-dB vs leads, lof-k5 | final AUC | 0.992 | 0.817 | -0.1745 | -0.1035 | 2/0/10 | 0.002 (12) |
| isgad-dB vs leads, lof-k5 | AUC | 1.000 | 0.994 | -0.0056 | -0.0003 | 1/2/9 | 0.018 (10) |
| isgad-dBplus vs leads, lof-k5 | AUC (stream) | 0.976 | 0.901 | -0.0743 | -0.0314 | 2/0/10 | 0.002 (12) |
| isgad-dBplus vs leads, lof-k5 | mean prefix AUC (q >= 1,024) | 0.709 | 0.657 | -0.0514 | -0.0093 | 3/0/9 | 0.027 (12) |
| isgad-dBplus vs leads, lof-k5 | AUC (pre-compl.) | 0.801 | 0.763 | -0.0385 | -0.0192 | 3/0/9 | 0.077 (12) |
| isgad-dBplus vs leads, lof-k5 | FPR (pre-compl.) | 0.005 | 0.017 | +0.0120 | +0.0101 | 2/1/9 | 0.024 (11) |
| isgad-dBplus vs leads, lof-k5 | FPR (growing benign) | 0.014 | 0.030 | +0.0159 | +0.0144 | 0/0/12 | 0.000 (12) |
| isgad-dBplus vs leads, lof-k5 | benign ever alarmed | 0.151 | 0.212 | +0.0608 | +0.0667 | 2/1/9 | 0.010 (11) |
| isgad-dBplus vs leads, lof-k5 | attacks detected | 1.000 | 0.900 | -0.1000 | -0.0175 | 0/3/9 | 0.004 (9) |
| isgad-dBplus vs leads, lof-k5 | median delay, misses = never | 6,854 | 7,754 | +900 | -351 | 6/0/6 | 0.369 (12) |
| isgad-dBplus vs leads, lof-k5 | AUC@9.7k | 0.787 | 0.745 | -0.0421 | -0.0051 | 5/0/7 | 0.339 (12) |
| isgad-dBplus vs leads, lof-k5 | final AUC | 0.992 | 0.914 | -0.0784 | -0.0263 | 2/0/10 | 0.002 (12) |
| isgad-dBplus vs leads, lof-k5 | AUC | 1.000 | 0.979 | -0.0205 | -0.0059 | 1/1/10 | 0.003 (11) |
| concat vs leads, lof-k5 | AUC (stream) | 0.976 | 0.962 | -0.0139 | -0.0067 | 5/0/7 | 0.110 (12) |
| concat vs leads, lof-k5 | mean prefix AUC (q >= 1,024) | 0.709 | 0.714 | +0.0050 | +0.0028 | 8/0/4 | 0.233 (12) |
| concat vs leads, lof-k5 | AUC (pre-compl.) | 0.801 | 0.807 | +0.0052 | +0.0027 | 8/0/4 | 0.380 (12) |
| concat vs leads, lof-k5 | FPR (pre-compl.) | 0.005 | 0.007 | +0.0014 | +0.0014 | 2/3/7 | 0.359 (9) |
| concat vs leads, lof-k5 | FPR (growing benign) | 0.014 | 0.023 | +0.0090 | +0.0069 | 2/0/10 | 0.012 (12) |
| concat vs leads, lof-k5 | benign ever alarmed | 0.151 | 0.181 | +0.0301 | +0.0111 | 4/0/8 | 0.146 (12) |
| concat vs leads, lof-k5 | attacks detected | 1.000 | 1.000 | +0.0000 | +0.0000 | 0/12/0 | - |
| concat vs leads, lof-k5 | median delay, misses = never | 6,854 | 6,208 | -646 | +0 | 5/4/3 | 0.367 (8) |
| concat vs leads, lof-k5 | AUC@9.7k | 0.787 | 0.796 | +0.0088 | +0.0051 | 6/0/6 | 0.339 (12) |
| concat vs leads, lof-k5 | final AUC | 0.992 | 0.977 | -0.0146 | -0.0055 | 4/2/6 | 0.084 (10) |
| concat vs leads, lof-k5 | AUC | 1.000 | 0.995 | -0.0051 | +0.0000 | 1/6/5 | 0.156 (6) |
| isgad-dB vs leads, knn-k1 | AUC (stream) | 0.965 | 0.937 | -0.0272 | -0.0035 | 4/0/8 | 0.092 (12) |
| isgad-dB vs leads, knn-k1 | mean prefix AUC (q >= 1,024) | 0.714 | 0.697 | -0.0170 | +0.0002 | 6/0/6 | 0.470 (12) |
| isgad-dB vs leads, knn-k1 | AUC (pre-compl.) | 0.811 | 0.784 | -0.0270 | -0.0275 | 3/0/9 | 0.042 (12) |
| isgad-dB vs leads, knn-k1 | FPR (pre-compl.) | 0.007 | 0.017 | +0.0106 | +0.0092 | 4/0/8 | 0.020 (12) |
| isgad-dB vs leads, knn-k1 | FPR (growing benign) | 0.012 | 0.020 | +0.0084 | +0.0055 | 1/0/11 | 0.001 (12) |
| isgad-dB vs leads, knn-k1 | benign ever alarmed | 0.120 | 0.153 | +0.0331 | +0.0180 | 1/1/10 | 0.012 (11) |
| isgad-dB vs leads, knn-k1 | attacks detected | 1.000 | 0.955 | -0.0446 | +0.0000 | 0/9/3 | 0.250 (3) |
| isgad-dB vs leads, knn-k1 | median delay, misses = never | 7,387 | 6,593 | -794 | -388 | 6/4/2 | 0.336 (8) |
| isgad-dB vs leads, knn-k1 | AUC@9.7k | 0.775 | 0.744 | -0.0314 | -0.0013 | 5/0/7 | 0.791 (12) |
| isgad-dB vs leads, knn-k1 | final AUC | 0.986 | 0.956 | -0.0299 | -0.0023 | 2/0/10 | 0.042 (12) |
| isgad-dB vs leads, knn-k1 | AUC | 1.000 | 0.986 | -0.0132 | -0.0070 | 0/3/9 | 0.004 (9) |
| isgad-dBplus vs leads, knn-k1 | AUC (stream) | 0.965 | 0.960 | -0.0043 | +0.0013 | 7/0/5 | 0.970 (12) |
| isgad-dBplus vs leads, knn-k1 | mean prefix AUC (q >= 1,024) | 0.714 | 0.671 | -0.0430 | +0.0052 | 8/0/4 | 0.733 (12) |
| isgad-dBplus vs leads, knn-k1 | AUC (pre-compl.) | 0.811 | 0.785 | -0.0262 | +0.0081 | 7/0/5 | 0.910 (12) |
| isgad-dBplus vs leads, knn-k1 | FPR (pre-compl.) | 0.007 | 0.014 | +0.0076 | +0.0058 | 4/0/8 | 0.110 (12) |
| isgad-dBplus vs leads, knn-k1 | FPR (growing benign) | 0.012 | 0.019 | +0.0070 | +0.0077 | 2/0/10 | 0.005 (12) |
| isgad-dBplus vs leads, knn-k1 | benign ever alarmed | 0.120 | 0.161 | +0.0415 | +0.0400 | 0/0/12 | 0.000 (12) |
| isgad-dBplus vs leads, knn-k1 | attacks detected | 1.000 | 0.937 | -0.0633 | -0.0100 | 0/4/8 | 0.008 (8) |
| isgad-dBplus vs leads, knn-k1 | median delay, misses = never | 7,387 | 7,259 | -128 | -388 | 6/2/4 | 0.896 (10) |
| isgad-dBplus vs leads, knn-k1 | AUC@9.7k | 0.775 | 0.789 | +0.0132 | +0.0559 | 9/0/3 | 0.677 (12) |
| isgad-dBplus vs leads, knn-k1 | final AUC | 0.986 | 0.984 | -0.0016 | -0.0009 | 4/0/8 | 0.569 (12) |
| isgad-dBplus vs leads, knn-k1 | AUC | 1.000 | 0.990 | -0.0091 | -0.0034 | 0/6/6 | 0.031 (6) |
| concat vs leads, knn-k1 | AUC (stream) | 0.965 | 0.958 | -0.0072 | -0.0007 | 3/0/9 | 0.151 (12) |
| concat vs leads, knn-k1 | mean prefix AUC (q >= 1,024) | 0.714 | 0.712 | -0.0013 | -0.0011 | 3/0/9 | 0.151 (12) |
| concat vs leads, knn-k1 | AUC (pre-compl.) | 0.811 | 0.810 | -0.0005 | +0.0003 | 6/0/6 | 0.910 (12) |
| concat vs leads, knn-k1 | FPR (pre-compl.) | 0.007 | 0.007 | +0.0005 | +0.0000 | 5/3/4 | 0.637 (9) |
| concat vs leads, knn-k1 | FPR (growing benign) | 0.012 | 0.021 | +0.0086 | +0.0026 | 1/0/11 | 0.001 (12) |
| concat vs leads, knn-k1 | benign ever alarmed | 0.120 | 0.157 | +0.0371 | +0.0367 | 1/1/10 | 0.002 (11) |
| concat vs leads, knn-k1 | attacks detected | 1.000 | 0.982 | -0.0179 | +0.0000 | 0/11/1 | 1.000 (1) |
| concat vs leads, knn-k1 | median delay, misses = never | 7,387 | 6,381 | -1,006 | +0 | 5/4/3 | 0.445 (8) |
| concat vs leads, knn-k1 | AUC@9.7k | 0.775 | 0.793 | +0.0171 | +0.0095 | 9/0/3 | 0.110 (12) |
| concat vs leads, knn-k1 | final AUC | 0.986 | 0.976 | -0.0103 | -0.0010 | 3/3/6 | 0.164 (9) |
| concat vs leads, knn-k1 | AUC | 1.000 | 0.984 | -0.0159 | -0.0092 | 0/4/8 | 0.008 (8) |

### Same detector, equal reference sets: A = leads with ISGAD's 10 prototype graphs left out (leads-eqref), B = ISGAD representation

| comparison | metric | A | B | mean B - A | median B - A | W/T/L (B) | p (n non-zero) |
|---|---|---|---|---|---|---|---|
| isgad-dB vs leads-eqref, leads-cluster | AUC (stream) | 0.962 | 0.944 | -0.0174 | -0.0005 | 5/0/7 | 0.380 (12) |
| isgad-dB vs leads-eqref, leads-cluster | mean prefix AUC (q >= 1,024) | 0.708 | 0.695 | -0.0129 | -0.0079 | 3/0/9 | 0.092 (12) |
| isgad-dB vs leads-eqref, leads-cluster | AUC (pre-compl.) | 0.799 | 0.786 | -0.0124 | -0.0190 | 3/0/9 | 0.151 (12) |
| isgad-dB vs leads-eqref, leads-cluster | FPR (pre-compl.) | 0.007 | 0.022 | +0.0157 | +0.0160 | 1/1/10 | 0.005 (11) |
| isgad-dB vs leads-eqref, leads-cluster | FPR (growing benign) | 0.027 | 0.025 | -0.0016 | +0.0033 | 5/0/7 | 0.791 (12) |
| isgad-dB vs leads-eqref, leads-cluster | benign ever alarmed | 0.236 | 0.254 | +0.0177 | +0.0267 | 2/0/10 | 0.196 (12) |
| isgad-dB vs leads-eqref, leads-cluster | attacks detected | 1.000 | 0.995 | -0.0050 | +0.0000 | 0/9/3 | 0.250 (3) |
| isgad-dB vs leads-eqref, leads-cluster | median delay, misses = never | 6,609 | 6,229 | -380 | +0 | 2/9/1 | 0.500 (3) |
| isgad-dB vs leads-eqref, leads-cluster | AUC@9.7k | 0.746 | 0.762 | +0.0161 | +0.0205 | 7/0/5 | 0.519 (12) |
| isgad-dB vs leads-eqref, leads-cluster | final AUC | 0.984 | 0.965 | -0.0189 | +0.0003 | 6/0/6 | 0.622 (12) |
| isgad-dB vs leads-eqref, leads-cluster | AUC | 0.999 | 0.935 | -0.0644 | -0.0676 | 0/0/12 | 0.000 (12) |
| isgad-dBplus vs leads-eqref, leads-cluster | AUC (stream) | 0.962 | 0.914 | -0.0480 | -0.0190 | 4/0/8 | 0.027 (12) |
| isgad-dBplus vs leads-eqref, leads-cluster | mean prefix AUC (q >= 1,024) | 0.708 | 0.660 | -0.0481 | -0.0109 | 2/0/10 | 0.007 (12) |
| isgad-dBplus vs leads-eqref, leads-cluster | AUC (pre-compl.) | 0.799 | 0.766 | -0.0328 | -0.0286 | 4/0/8 | 0.042 (12) |
| isgad-dBplus vs leads-eqref, leads-cluster | FPR (pre-compl.) | 0.007 | 0.018 | +0.0113 | +0.0100 | 1/2/9 | 0.004 (10) |
| isgad-dBplus vs leads-eqref, leads-cluster | FPR (growing benign) | 0.027 | 0.028 | +0.0012 | +0.0058 | 3/0/9 | 0.339 (12) |
| isgad-dBplus vs leads-eqref, leads-cluster | benign ever alarmed | 0.236 | 0.224 | -0.0120 | -0.0067 | 6/1/5 | 0.477 (11) |
| isgad-dBplus vs leads-eqref, leads-cluster | attacks detected | 1.000 | 0.855 | -0.1454 | -0.0200 | 0/2/10 | 0.002 (10) |
| isgad-dBplus vs leads-eqref, leads-cluster | median delay, misses = never | 6,609 | 8,227 | +1,618 | +2,823 | 4/1/7 | 0.089 (11) |
| isgad-dBplus vs leads-eqref, leads-cluster | AUC@9.7k | 0.746 | 0.763 | +0.0169 | +0.0308 | 8/0/4 | 0.266 (12) |
| isgad-dBplus vs leads-eqref, leads-cluster | final AUC | 0.984 | 0.939 | -0.0454 | -0.0076 | 3/0/9 | 0.092 (12) |
| isgad-dBplus vs leads-eqref, leads-cluster | AUC | 0.999 | 0.971 | -0.0285 | -0.0162 | 0/3/9 | 0.004 (9) |
| concat vs leads-eqref, leads-cluster | AUC (stream) | 0.962 | 0.934 | -0.0278 | -0.0002 | 6/0/6 | 0.339 (12) |
| concat vs leads-eqref, leads-cluster | mean prefix AUC (q >= 1,024) | 0.708 | 0.709 | +0.0002 | +0.0007 | 6/0/6 | 0.970 (12) |
| concat vs leads-eqref, leads-cluster | AUC (pre-compl.) | 0.799 | 0.804 | +0.0054 | +0.0082 | 8/0/4 | 0.204 (12) |
| concat vs leads-eqref, leads-cluster | FPR (pre-compl.) | 0.007 | 0.013 | +0.0060 | +0.0010 | 3/3/6 | 0.203 (9) |
| concat vs leads-eqref, leads-cluster | FPR (growing benign) | 0.027 | 0.032 | +0.0058 | +0.0041 | 4/0/8 | 0.077 (12) |
| concat vs leads-eqref, leads-cluster | benign ever alarmed | 0.236 | 0.256 | +0.0203 | -0.0027 | 6/0/6 | 0.414 (12) |
| concat vs leads-eqref, leads-cluster | attacks detected | 1.000 | 1.000 | +0.0000 | +0.0000 | 0/12/0 | - |
| concat vs leads-eqref, leads-cluster | median delay, misses = never | 6,609 | 5,614 | -995 | +0 | 5/6/1 | 0.094 (6) |
| concat vs leads-eqref, leads-cluster | AUC@9.7k | 0.746 | 0.768 | +0.0228 | +0.0085 | 7/0/5 | 0.176 (12) |
| concat vs leads-eqref, leads-cluster | final AUC | 0.984 | 0.950 | -0.0339 | -0.0035 | 6/0/6 | 0.204 (12) |
| concat vs leads-eqref, leads-cluster | AUC | 0.999 | 0.961 | -0.0380 | -0.0395 | 0/2/10 | 0.002 (10) |
| isgad-dB vs leads-eqref, leads-oof | AUC (stream) | 0.926 | 0.932 | +0.0069 | -0.0026 | 6/0/6 | 0.970 (12) |
| isgad-dB vs leads-eqref, leads-oof | mean prefix AUC (q >= 1,024) | 0.708 | 0.693 | -0.0152 | -0.0119 | 3/0/9 | 0.052 (12) |
| isgad-dB vs leads-eqref, leads-oof | AUC (pre-compl.) | 0.798 | 0.777 | -0.0213 | -0.0316 | 3/0/9 | 0.077 (12) |
| isgad-dB vs leads-eqref, leads-oof | FPR (pre-compl.) | 0.008 | 0.023 | +0.0157 | +0.0094 | 1/1/10 | 0.005 (11) |
| isgad-dB vs leads-eqref, leads-oof | FPR (growing benign) | 0.027 | 0.028 | +0.0015 | +0.0001 | 6/0/6 | 0.733 (12) |
| isgad-dB vs leads-eqref, leads-oof | benign ever alarmed | 0.229 | 0.241 | +0.0123 | -0.0000 | 6/0/6 | 0.718 (12) |
| isgad-dB vs leads-eqref, leads-oof | attacks detected | 0.999 | 0.922 | -0.0762 | +0.0000 | 2/7/3 | 0.312 (5) |
| isgad-dB vs leads-eqref, leads-oof | median delay, misses = never | 6,292 | 5,937 | -355 | +0 | 3/6/3 | 0.500 (6) |
| isgad-dB vs leads-eqref, leads-oof | AUC@9.7k | 0.756 | 0.751 | -0.0054 | +0.0045 | 6/0/6 | 0.910 (12) |
| isgad-dB vs leads-eqref, leads-oof | final AUC | 0.945 | 0.950 | +0.0054 | -0.0055 | 6/0/6 | 0.970 (12) |
| isgad-dB vs leads-eqref, leads-oof | AUC | 0.999 | 0.935 | -0.0644 | -0.0676 | 0/0/12 | 0.000 (12) |
| isgad-dBplus vs leads-eqref, leads-oof | AUC (stream) | 0.926 | 0.949 | +0.0239 | -0.0013 | 5/0/7 | 0.677 (12) |
| isgad-dBplus vs leads-eqref, leads-oof | mean prefix AUC (q >= 1,024) | 0.708 | 0.665 | -0.0432 | -0.0053 | 3/0/9 | 0.110 (12) |
| isgad-dBplus vs leads-eqref, leads-oof | AUC (pre-compl.) | 0.798 | 0.776 | -0.0225 | -0.0054 | 5/0/7 | 0.470 (12) |
| isgad-dBplus vs leads-eqref, leads-oof | FPR (pre-compl.) | 0.008 | 0.016 | +0.0080 | +0.0068 | 4/1/7 | 0.102 (11) |
| isgad-dBplus vs leads-eqref, leads-oof | FPR (growing benign) | 0.027 | 0.025 | -0.0013 | -0.0011 | 8/0/4 | 0.733 (12) |
| isgad-dBplus vs leads-eqref, leads-oof | benign ever alarmed | 0.229 | 0.188 | -0.0409 | -0.0422 | 10/1/1 | 0.005 (11) |
| isgad-dBplus vs leads-eqref, leads-oof | attacks detected | 0.999 | 0.921 | -0.0779 | -0.0150 | 0/3/9 | 0.004 (9) |
| isgad-dBplus vs leads-eqref, leads-oof | median delay, misses = never | 6,292 | 7,053 | +761 | +652 | 5/0/7 | 0.457 (12) |
| isgad-dBplus vs leads-eqref, leads-oof | AUC@9.7k | 0.756 | 0.778 | +0.0225 | +0.0521 | 9/0/3 | 0.380 (12) |
| isgad-dBplus vs leads-eqref, leads-oof | final AUC | 0.945 | 0.977 | +0.0321 | -0.0012 | 5/0/7 | 0.569 (12) |
| isgad-dBplus vs leads-eqref, leads-oof | AUC | 0.999 | 0.971 | -0.0285 | -0.0162 | 0/3/9 | 0.004 (9) |
| concat vs leads-eqref, leads-oof | AUC (stream) | 0.926 | 0.947 | +0.0216 | -0.0010 | 6/0/6 | 0.733 (12) |
| concat vs leads-eqref, leads-oof | mean prefix AUC (q >= 1,024) | 0.708 | 0.707 | -0.0011 | +0.0004 | 6/0/6 | 0.791 (12) |
| concat vs leads-eqref, leads-oof | AUC (pre-compl.) | 0.798 | 0.802 | +0.0033 | +0.0082 | 8/0/4 | 0.424 (12) |
| concat vs leads-eqref, leads-oof | FPR (pre-compl.) | 0.008 | 0.011 | +0.0036 | +0.0002 | 4/2/6 | 0.275 (10) |
| concat vs leads-eqref, leads-oof | FPR (growing benign) | 0.027 | 0.032 | +0.0055 | -0.0004 | 6/0/6 | 0.519 (12) |
| concat vs leads-eqref, leads-oof | benign ever alarmed | 0.229 | 0.224 | -0.0043 | -0.0258 | 8/0/4 | 0.519 (12) |
| concat vs leads-eqref, leads-oof | attacks detected | 0.999 | 0.989 | -0.0100 | +0.0000 | 3/7/2 | 0.812 (5) |
| concat vs leads-eqref, leads-oof | median delay, misses = never | 6,292 | 7,110 | +818 | +0 | 2/5/5 | 0.281 (7) |
| concat vs leads-eqref, leads-oof | AUC@9.7k | 0.756 | 0.763 | +0.0071 | -0.0021 | 6/0/6 | 0.910 (12) |
| concat vs leads-eqref, leads-oof | final AUC | 0.945 | 0.963 | +0.0180 | +0.0030 | 7/0/5 | 0.791 (12) |
| concat vs leads-eqref, leads-oof | AUC | 0.999 | 0.961 | -0.0380 | -0.0395 | 0/2/10 | 0.002 (10) |
| isgad-dB vs leads-eqref, lof-k5 | AUC (stream) | 0.963 | 0.813 | -0.1506 | -0.0959 | 2/0/10 | 0.005 (12) |
| isgad-dB vs leads-eqref, lof-k5 | mean prefix AUC (q >= 1,024) | 0.709 | 0.684 | -0.0244 | -0.0042 | 5/0/7 | 0.204 (12) |
| isgad-dB vs leads-eqref, lof-k5 | AUC (pre-compl.) | 0.802 | 0.779 | -0.0228 | +0.0040 | 7/0/5 | 0.424 (12) |
| isgad-dB vs leads-eqref, lof-k5 | FPR (pre-compl.) | 0.007 | 0.021 | +0.0141 | +0.0085 | 0/1/11 | 0.001 (11) |
| isgad-dB vs leads-eqref, lof-k5 | FPR (growing benign) | 0.022 | 0.027 | +0.0053 | +0.0042 | 1/0/11 | 0.009 (12) |
| isgad-dB vs leads-eqref, lof-k5 | benign ever alarmed | 0.186 | 0.205 | +0.0196 | +0.0160 | 4/0/8 | 0.233 (12) |
| isgad-dB vs leads-eqref, lof-k5 | attacks detected | 1.000 | 0.953 | -0.0462 | +0.0000 | 1/8/3 | 0.250 (4) |
| isgad-dB vs leads-eqref, lof-k5 | median delay, misses = never | 6,630 | 6,490 | -141 | +0 | 5/4/3 | 0.812 (8) |
| isgad-dB vs leads-eqref, lof-k5 | AUC@9.7k | 0.784 | 0.741 | -0.0425 | -0.0057 | 5/0/7 | 0.339 (12) |
| isgad-dB vs leads-eqref, lof-k5 | final AUC | 0.980 | 0.817 | -0.1628 | -0.0992 | 2/0/10 | 0.002 (12) |
| isgad-dB vs leads-eqref, lof-k5 | AUC | 1.000 | 0.994 | -0.0056 | -0.0004 | 1/2/9 | 0.008 (10) |
| isgad-dBplus vs leads-eqref, lof-k5 | AUC (stream) | 0.963 | 0.901 | -0.0620 | -0.0297 | 2/0/10 | 0.002 (12) |
| isgad-dBplus vs leads-eqref, lof-k5 | mean prefix AUC (q >= 1,024) | 0.709 | 0.657 | -0.0514 | -0.0094 | 2/0/10 | 0.016 (12) |
| isgad-dBplus vs leads-eqref, lof-k5 | AUC (pre-compl.) | 0.802 | 0.763 | -0.0389 | -0.0189 | 3/0/9 | 0.052 (12) |
| isgad-dBplus vs leads-eqref, lof-k5 | FPR (pre-compl.) | 0.007 | 0.017 | +0.0108 | +0.0086 | 2/1/9 | 0.042 (11) |
| isgad-dBplus vs leads-eqref, lof-k5 | FPR (growing benign) | 0.022 | 0.030 | +0.0079 | +0.0093 | 2/0/10 | 0.027 (12) |
| isgad-dBplus vs leads-eqref, lof-k5 | benign ever alarmed | 0.186 | 0.212 | +0.0260 | +0.0467 | 3/0/9 | 0.204 (12) |
| isgad-dBplus vs leads-eqref, lof-k5 | attacks detected | 1.000 | 0.900 | -0.0996 | -0.0175 | 0/3/9 | 0.004 (9) |
| isgad-dBplus vs leads-eqref, lof-k5 | median delay, misses = never | 6,630 | 7,754 | +1,124 | +1,060 | 5/0/7 | 0.226 (12) |
| isgad-dBplus vs leads-eqref, lof-k5 | AUC@9.7k | 0.784 | 0.745 | -0.0390 | -0.0003 | 5/0/7 | 0.470 (12) |
| isgad-dBplus vs leads-eqref, lof-k5 | final AUC | 0.980 | 0.914 | -0.0667 | -0.0240 | 2/0/10 | 0.002 (12) |
| isgad-dBplus vs leads-eqref, lof-k5 | AUC | 1.000 | 0.979 | -0.0206 | -0.0059 | 0/1/11 | 0.001 (11) |
| concat vs leads-eqref, lof-k5 | AUC (stream) | 0.963 | 0.962 | -0.0016 | +0.0005 | 6/0/6 | 0.622 (12) |
| concat vs leads-eqref, lof-k5 | mean prefix AUC (q >= 1,024) | 0.709 | 0.714 | +0.0050 | +0.0033 | 9/0/3 | 0.204 (12) |
| concat vs leads-eqref, lof-k5 | AUC (pre-compl.) | 0.802 | 0.807 | +0.0048 | +0.0043 | 7/0/5 | 0.424 (12) |
| concat vs leads-eqref, lof-k5 | FPR (pre-compl.) | 0.007 | 0.007 | +0.0001 | +0.0000 | 5/2/5 | 0.980 (10) |
| concat vs leads-eqref, lof-k5 | FPR (growing benign) | 0.022 | 0.023 | +0.0010 | +0.0002 | 4/0/8 | 0.622 (12) |
| concat vs leads-eqref, lof-k5 | benign ever alarmed | 0.186 | 0.181 | -0.0047 | -0.0089 | 6/1/5 | 0.655 (11) |
| concat vs leads-eqref, lof-k5 | attacks detected | 1.000 | 1.000 | +0.0004 | +0.0000 | 1/11/0 | 1.000 (1) |
| concat vs leads-eqref, lof-k5 | median delay, misses = never | 6,630 | 6,208 | -422 | +0 | 4/4/4 | 0.641 (8) |
| concat vs leads-eqref, lof-k5 | AUC@9.7k | 0.784 | 0.796 | +0.0119 | +0.0051 | 6/0/6 | 0.380 (12) |
| concat vs leads-eqref, lof-k5 | final AUC | 0.980 | 0.977 | -0.0029 | +0.0000 | 5/2/5 | 0.492 (10) |
| concat vs leads-eqref, lof-k5 | AUC | 1.000 | 0.995 | -0.0052 | +0.0000 | 3/5/4 | 0.203 (7) |
| isgad-dB vs leads-eqref, knn-k1 | AUC (stream) | 0.946 | 0.937 | -0.0087 | -0.0015 | 6/0/6 | 0.470 (12) |
| isgad-dB vs leads-eqref, knn-k1 | mean prefix AUC (q >= 1,024) | 0.714 | 0.697 | -0.0168 | -0.0000 | 6/0/6 | 0.424 (12) |
| isgad-dB vs leads-eqref, knn-k1 | AUC (pre-compl.) | 0.812 | 0.784 | -0.0279 | -0.0287 | 3/0/9 | 0.034 (12) |
| isgad-dB vs leads-eqref, knn-k1 | FPR (pre-compl.) | 0.007 | 0.017 | +0.0108 | +0.0092 | 3/0/9 | 0.015 (12) |
| isgad-dB vs leads-eqref, knn-k1 | FPR (growing benign) | 0.023 | 0.020 | -0.0029 | +0.0013 | 4/0/8 | 0.677 (12) |
| isgad-dB vs leads-eqref, knn-k1 | benign ever alarmed | 0.144 | 0.153 | +0.0086 | +0.0100 | 3/1/8 | 0.331 (11) |
| isgad-dB vs leads-eqref, knn-k1 | attacks detected | 0.999 | 0.955 | -0.0438 | +0.0000 | 1/8/3 | 0.250 (4) |
| isgad-dB vs leads-eqref, knn-k1 | median delay, misses = never | 7,387 | 6,593 | -794 | -388 | 6/4/2 | 0.336 (8) |
| isgad-dB vs leads-eqref, knn-k1 | AUC@9.7k | 0.777 | 0.744 | -0.0330 | -0.0054 | 5/0/7 | 0.677 (12) |
| isgad-dB vs leads-eqref, knn-k1 | final AUC | 0.967 | 0.956 | -0.0104 | +0.0013 | 6/0/6 | 0.424 (12) |
| isgad-dB vs leads-eqref, knn-k1 | AUC | 1.000 | 0.986 | -0.0134 | -0.0070 | 0/3/9 | 0.004 (9) |
| isgad-dBplus vs leads-eqref, knn-k1 | AUC (stream) | 0.946 | 0.960 | +0.0143 | +0.0031 | 8/0/4 | 0.677 (12) |
| isgad-dBplus vs leads-eqref, knn-k1 | mean prefix AUC (q >= 1,024) | 0.714 | 0.671 | -0.0428 | +0.0052 | 9/0/3 | 0.677 (12) |
| isgad-dBplus vs leads-eqref, knn-k1 | AUC (pre-compl.) | 0.812 | 0.785 | -0.0271 | +0.0052 | 7/0/5 | 0.970 (12) |
| isgad-dBplus vs leads-eqref, knn-k1 | FPR (pre-compl.) | 0.007 | 0.014 | +0.0078 | +0.0069 | 4/0/8 | 0.092 (12) |
| isgad-dBplus vs leads-eqref, knn-k1 | FPR (growing benign) | 0.023 | 0.019 | -0.0043 | +0.0025 | 6/0/6 | 0.733 (12) |
| isgad-dBplus vs leads-eqref, knn-k1 | benign ever alarmed | 0.144 | 0.161 | +0.0170 | +0.0100 | 3/1/8 | 0.182 (11) |
| isgad-dBplus vs leads-eqref, knn-k1 | attacks detected | 0.999 | 0.937 | -0.0625 | -0.0100 | 0/4/8 | 0.008 (8) |
| isgad-dBplus vs leads-eqref, knn-k1 | median delay, misses = never | 7,387 | 7,259 | -128 | -388 | 6/2/4 | 0.896 (10) |
| isgad-dBplus vs leads-eqref, knn-k1 | AUC@9.7k | 0.777 | 0.789 | +0.0117 | +0.0539 | 9/0/3 | 0.677 (12) |
| isgad-dBplus vs leads-eqref, knn-k1 | final AUC | 0.967 | 0.984 | +0.0178 | +0.0052 | 9/0/3 | 0.077 (12) |
| isgad-dBplus vs leads-eqref, knn-k1 | AUC | 1.000 | 0.990 | -0.0092 | -0.0034 | 0/6/6 | 0.031 (6) |
| concat vs leads-eqref, knn-k1 | AUC (stream) | 0.946 | 0.958 | +0.0113 | +0.0018 | 7/0/5 | 0.569 (12) |
| concat vs leads-eqref, knn-k1 | mean prefix AUC (q >= 1,024) | 0.714 | 0.712 | -0.0011 | -0.0012 | 4/0/8 | 0.129 (12) |
| concat vs leads-eqref, knn-k1 | AUC (pre-compl.) | 0.812 | 0.810 | -0.0014 | -0.0030 | 4/0/8 | 0.519 (12) |
| concat vs leads-eqref, knn-k1 | FPR (pre-compl.) | 0.007 | 0.007 | +0.0007 | +0.0000 | 5/3/4 | 0.637 (9) |
| concat vs leads-eqref, knn-k1 | FPR (growing benign) | 0.023 | 0.021 | -0.0027 | +0.0011 | 5/0/7 | 0.733 (12) |
| concat vs leads-eqref, knn-k1 | benign ever alarmed | 0.144 | 0.157 | +0.0126 | +0.0144 | 3/2/7 | 0.160 (10) |
| concat vs leads-eqref, knn-k1 | attacks detected | 0.999 | 0.982 | -0.0171 | +0.0000 | 1/10/1 | 1.000 (2) |
| concat vs leads-eqref, knn-k1 | median delay, misses = never | 7,387 | 6,381 | -1,006 | +0 | 5/4/3 | 0.445 (8) |
| concat vs leads-eqref, knn-k1 | AUC@9.7k | 0.777 | 0.793 | +0.0155 | +0.0096 | 8/0/4 | 0.339 (12) |
| concat vs leads-eqref, knn-k1 | final AUC | 0.967 | 0.976 | +0.0092 | +0.0044 | 8/1/3 | 0.638 (11) |
| concat vs leads-eqref, knn-k1 | AUC | 1.000 | 0.984 | -0.0160 | -0.0092 | 0/4/8 | 0.008 (8) |

### concat: what adding the d_B block changes (A = concat restricted to its LEADS block, same z-scoring and reference set; B = concat), and what the z-scoring changes (A = leads-eqref, B = concat LEADS block)

| comparison | metric | A | B | mean B - A | median B - A | W/T/L (B) | p (n non-zero) |
|---|---|---|---|---|---|---|---|
| concat vs concat-leadsblock, leads-cluster | AUC (stream) | 0.954 | 0.934 | -0.0204 | -0.0043 | 5/0/7 | 0.301 (12) |
| concat vs concat-leadsblock, leads-cluster | AUC (pre-compl.) | 0.800 | 0.804 | +0.0041 | +0.0022 | 7/0/5 | 0.176 (12) |
| concat vs concat-leadsblock, leads-cluster | FPR (pre-compl.) | 0.014 | 0.013 | -0.0012 | +0.0000 | 3/6/3 | 0.438 (6) |
| concat vs concat-leadsblock, leads-cluster | FPR (growing benign) | 0.030 | 0.032 | +0.0024 | +0.0023 | 3/0/9 | 0.110 (12) |
| concat vs concat-leadsblock, leads-cluster | benign ever alarmed | 0.244 | 0.256 | +0.0121 | +0.0193 | 3/1/8 | 0.102 (11) |
| concat vs concat-leadsblock, leads-cluster | AUC | 0.962 | 0.961 | -0.0006 | -0.0011 | 2/2/8 | 0.322 (10) |
| concat-leadsblock vs leads-eqref, leads-cluster | AUC (stream) | 0.962 | 0.954 | -0.0074 | -0.0025 | 4/0/8 | 0.380 (12) |
| concat-leadsblock vs leads-eqref, leads-cluster | AUC (pre-compl.) | 0.799 | 0.800 | +0.0013 | +0.0014 | 7/0/5 | 0.622 (12) |
| concat-leadsblock vs leads-eqref, leads-cluster | FPR (pre-compl.) | 0.007 | 0.014 | +0.0072 | +0.0016 | 3/3/6 | 0.164 (9) |
| concat-leadsblock vs leads-eqref, leads-cluster | FPR (growing benign) | 0.027 | 0.030 | +0.0035 | -0.0002 | 7/0/5 | 0.519 (12) |
| concat-leadsblock vs leads-eqref, leads-cluster | benign ever alarmed | 0.236 | 0.244 | +0.0082 | -0.0127 | 7/0/5 | 0.970 (12) |
| concat-leadsblock vs leads-eqref, leads-cluster | AUC | 0.999 | 0.962 | -0.0374 | -0.0468 | 0/3/9 | 0.004 (9) |
| concat vs concat-leadsblock, leads-oof | AUC (stream) | 0.958 | 0.947 | -0.0113 | -0.0029 | 6/0/6 | 0.339 (12) |
| concat vs concat-leadsblock, leads-oof | AUC (pre-compl.) | 0.798 | 0.802 | +0.0040 | +0.0026 | 9/0/3 | 0.151 (12) |
| concat vs concat-leadsblock, leads-oof | FPR (pre-compl.) | 0.008 | 0.011 | +0.0039 | +0.0021 | 1/5/6 | 0.031 (7) |
| concat vs concat-leadsblock, leads-oof | FPR (growing benign) | 0.034 | 0.032 | -0.0020 | +0.0002 | 6/0/6 | 0.733 (12) |
| concat vs concat-leadsblock, leads-oof | benign ever alarmed | 0.211 | 0.224 | +0.0136 | -0.0053 | 6/1/5 | 0.983 (11) |
| concat vs concat-leadsblock, leads-oof | AUC | 0.962 | 0.961 | -0.0006 | -0.0011 | 2/2/8 | 0.322 (10) |
| concat-leadsblock vs leads-eqref, leads-oof | AUC (stream) | 0.926 | 0.958 | +0.0329 | -0.0030 | 5/0/7 | 0.733 (12) |
| concat-leadsblock vs leads-eqref, leads-oof | AUC (pre-compl.) | 0.798 | 0.798 | -0.0008 | +0.0044 | 8/0/4 | 0.622 (12) |
| concat-leadsblock vs leads-eqref, leads-oof | FPR (pre-compl.) | 0.008 | 0.008 | -0.0003 | -0.0030 | 7/2/3 | 0.869 (10) |
| concat-leadsblock vs leads-eqref, leads-oof | FPR (growing benign) | 0.027 | 0.034 | +0.0075 | +0.0046 | 4/0/8 | 0.129 (12) |
| concat-leadsblock vs leads-eqref, leads-oof | benign ever alarmed | 0.229 | 0.211 | -0.0179 | -0.0333 | 7/0/5 | 0.519 (12) |
| concat-leadsblock vs leads-eqref, leads-oof | AUC | 0.999 | 0.962 | -0.0374 | -0.0468 | 0/3/9 | 0.004 (9) |
| concat vs concat-leadsblock, lof-k5 | AUC (stream) | 0.973 | 0.962 | -0.0117 | -0.0061 | 3/0/9 | 0.034 (12) |
| concat vs concat-leadsblock, lof-k5 | AUC (pre-compl.) | 0.801 | 0.807 | +0.0056 | +0.0016 | 9/0/3 | 0.052 (12) |
| concat vs concat-leadsblock, lof-k5 | FPR (pre-compl.) | 0.007 | 0.007 | -0.0007 | +0.0000 | 4/8/0 | 0.125 (4) |
| concat vs concat-leadsblock, lof-k5 | FPR (growing benign) | 0.021 | 0.023 | +0.0019 | +0.0002 | 5/0/7 | 0.339 (12) |
| concat vs concat-leadsblock, lof-k5 | benign ever alarmed | 0.183 | 0.181 | -0.0020 | +0.0000 | 4/3/5 | 0.910 (9) |
| concat vs concat-leadsblock, lof-k5 | AUC | 0.996 | 0.995 | -0.0012 | +0.0001 | 7/3/2 | 0.301 (9) |
| concat-leadsblock vs leads-eqref, lof-k5 | AUC (stream) | 0.963 | 0.973 | +0.0101 | +0.0019 | 8/0/4 | 0.380 (12) |
| concat-leadsblock vs leads-eqref, lof-k5 | AUC (pre-compl.) | 0.802 | 0.801 | -0.0008 | -0.0023 | 5/0/7 | 0.791 (12) |
| concat-leadsblock vs leads-eqref, lof-k5 | FPR (pre-compl.) | 0.007 | 0.007 | +0.0008 | +0.0008 | 4/2/6 | 0.678 (10) |
| concat-leadsblock vs leads-eqref, lof-k5 | FPR (growing benign) | 0.022 | 0.021 | -0.0010 | -0.0014 | 6/0/6 | 0.733 (12) |
| concat-leadsblock vs leads-eqref, lof-k5 | benign ever alarmed | 0.186 | 0.183 | -0.0027 | +0.0167 | 4/1/7 | 0.966 (11) |
| concat-leadsblock vs leads-eqref, lof-k5 | AUC | 1.000 | 0.996 | -0.0040 | -0.0015 | 1/2/9 | 0.004 (10) |
| concat vs concat-leadsblock, knn-k1 | AUC (stream) | 0.964 | 0.958 | -0.0068 | -0.0001 | 6/0/6 | 0.677 (12) |
| concat vs concat-leadsblock, knn-k1 | AUC (pre-compl.) | 0.811 | 0.810 | -0.0012 | -0.0008 | 4/0/8 | 0.233 (12) |
| concat vs concat-leadsblock, knn-k1 | FPR (pre-compl.) | 0.007 | 0.007 | +0.0008 | +0.0000 | 0/9/3 | 0.250 (3) |
| concat vs concat-leadsblock, knn-k1 | FPR (growing benign) | 0.023 | 0.021 | -0.0024 | -0.0011 | 9/0/3 | 0.009 (12) |
| concat vs concat-leadsblock, knn-k1 | benign ever alarmed | 0.159 | 0.157 | -0.0022 | -0.0033 | 6/1/5 | 0.718 (11) |
| concat vs concat-leadsblock, knn-k1 | AUC | 0.990 | 0.984 | -0.0068 | +0.0000 | 2/5/5 | 0.109 (7) |
| concat-leadsblock vs leads-eqref, knn-k1 | AUC (stream) | 0.946 | 0.964 | +0.0182 | -0.0005 | 5/0/7 | 0.791 (12) |
| concat-leadsblock vs leads-eqref, knn-k1 | AUC (pre-compl.) | 0.812 | 0.811 | -0.0002 | -0.0001 | 5/0/7 | 0.850 (12) |
| concat-leadsblock vs leads-eqref, knn-k1 | FPR (pre-compl.) | 0.007 | 0.007 | -0.0001 | +0.0000 | 5/3/4 | 0.977 (9) |
| concat-leadsblock vs leads-eqref, knn-k1 | FPR (growing benign) | 0.023 | 0.023 | -0.0003 | +0.0013 | 4/0/8 | 0.519 (12) |
| concat-leadsblock vs leads-eqref, knn-k1 | benign ever alarmed | 0.144 | 0.159 | +0.0148 | +0.0084 | 2/0/10 | 0.110 (12) |
| concat-leadsblock vs leads-eqref, knn-k1 | AUC | 1.000 | 0.990 | -0.0093 | -0.0042 | 0/5/7 | 0.016 (7) |

### Same representation: ISGAD's detector (B) against LEADS's stage-wise per-cluster detector (A)

| comparison | metric | A | B | mean B - A | median B - A | W/T/L (B) | p (n non-zero) |
|---|---|---|---|---|---|---|---|
| lof-k5 vs leads-cluster, leads | AUC (stream) | 0.969 | 0.976 | +0.0066 | +0.0088 | 10/0/2 | 0.042 (12) |
| lof-k5 vs leads-cluster, leads | mean prefix AUC (q >= 1,024) | 0.705 | 0.709 | +0.0032 | +0.0039 | 8/0/4 | 0.424 (12) |
| lof-k5 vs leads-cluster, leads | AUC (pre-compl.) | 0.797 | 0.801 | +0.0042 | +0.0038 | 6/0/6 | 0.519 (12) |
| lof-k5 vs leads-cluster, leads | FPR (pre-compl.) | 0.005 | 0.005 | +0.0003 | +0.0000 | 3/5/4 | 0.938 (7) |
| lof-k5 vs leads-cluster, leads | FPR (growing benign) | 0.016 | 0.014 | -0.0025 | -0.0013 | 6/0/6 | 0.470 (12) |
| lof-k5 vs leads-cluster, leads | benign ever alarmed | 0.204 | 0.151 | -0.0530 | -0.0427 | 8/2/2 | 0.014 (10) |
| lof-k5 vs leads-cluster, leads | attacks detected | 1.000 | 1.000 | +0.0000 | +0.0000 | 0/12/0 | - |
| lof-k5 vs leads-cluster, leads | median delay, misses = never | 6,674 | 6,854 | +181 | +0 | 4/3/5 | 0.977 (9) |
| lof-k5 vs leads-cluster, leads | AUC@9.7k | 0.733 | 0.787 | +0.0536 | +0.0503 | 9/0/3 | 0.016 (12) |
| knn-k1 vs leads-cluster, leads | AUC (stream) | 0.969 | 0.965 | -0.0042 | +0.0036 | 9/0/3 | 0.064 (12) |
| knn-k1 vs leads-cluster, leads | mean prefix AUC (q >= 1,024) | 0.705 | 0.714 | +0.0083 | +0.0032 | 8/0/4 | 0.110 (12) |
| knn-k1 vs leads-cluster, leads | AUC (pre-compl.) | 0.797 | 0.811 | +0.0135 | +0.0105 | 10/0/2 | 0.027 (12) |
| knn-k1 vs leads-cluster, leads | FPR (pre-compl.) | 0.005 | 0.007 | +0.0018 | +0.0006 | 4/2/6 | 0.320 (10) |
| knn-k1 vs leads-cluster, leads | FPR (growing benign) | 0.016 | 0.012 | -0.0041 | -0.0074 | 9/0/3 | 0.110 (12) |
| knn-k1 vs leads-cluster, leads | benign ever alarmed | 0.204 | 0.120 | -0.0844 | -0.0700 | 11/1/0 | 0.001 (11) |
| knn-k1 vs leads-cluster, leads | attacks detected | 1.000 | 1.000 | +0.0000 | +0.0000 | 0/12/0 | - |
| knn-k1 vs leads-cluster, leads | median delay, misses = never | 6,674 | 7,387 | +713 | +0 | 3/4/5 | 0.445 (8) |
| knn-k1 vs leads-cluster, leads | AUC@9.7k | 0.733 | 0.775 | +0.0422 | +0.0209 | 8/0/4 | 0.034 (12) |
| lof-k5 vs leads-cluster, leads-eqref | AUC (stream) | 0.962 | 0.963 | +0.0017 | +0.0151 | 10/0/2 | 0.042 (12) |
| lof-k5 vs leads-cluster, leads-eqref | mean prefix AUC (q >= 1,024) | 0.708 | 0.709 | +0.0002 | +0.0008 | 6/0/6 | 0.910 (12) |
| lof-k5 vs leads-cluster, leads-eqref | AUC (pre-compl.) | 0.799 | 0.802 | +0.0032 | -0.0047 | 5/0/7 | 0.569 (12) |
| lof-k5 vs leads-cluster, leads-eqref | FPR (pre-compl.) | 0.007 | 0.007 | -0.0000 | +0.0000 | 5/4/3 | 0.742 (8) |
| lof-k5 vs leads-cluster, leads-eqref | FPR (growing benign) | 0.027 | 0.022 | -0.0049 | -0.0006 | 6/0/6 | 0.470 (12) |
| lof-k5 vs leads-cluster, leads-eqref | benign ever alarmed | 0.236 | 0.186 | -0.0501 | -0.0613 | 8/1/3 | 0.023 (11) |
| lof-k5 vs leads-cluster, leads-eqref | attacks detected | 1.000 | 1.000 | -0.0004 | +0.0000 | 0/11/1 | 1.000 (1) |
| lof-k5 vs leads-cluster, leads-eqref | median delay, misses = never | 6,609 | 6,630 | +21 | +0 | 5/4/3 | 0.820 (8) |
| lof-k5 vs leads-cluster, leads-eqref | AUC@9.7k | 0.746 | 0.784 | +0.0380 | +0.0334 | 8/0/4 | 0.042 (12) |
| knn-k1 vs leads-cluster, leads-eqref | AUC (stream) | 0.962 | 0.946 | -0.0154 | +0.0026 | 8/0/4 | 0.519 (12) |
| knn-k1 vs leads-cluster, leads-eqref | mean prefix AUC (q >= 1,024) | 0.708 | 0.714 | +0.0052 | +0.0015 | 6/0/6 | 0.519 (12) |
| knn-k1 vs leads-cluster, leads-eqref | AUC (pre-compl.) | 0.799 | 0.812 | +0.0130 | +0.0076 | 9/0/3 | 0.052 (12) |
| knn-k1 vs leads-cluster, leads-eqref | FPR (pre-compl.) | 0.007 | 0.007 | +0.0001 | -0.0003 | 6/2/4 | 0.871 (10) |
| knn-k1 vs leads-cluster, leads-eqref | FPR (growing benign) | 0.027 | 0.023 | -0.0033 | -0.0039 | 8/0/4 | 0.339 (12) |
| knn-k1 vs leads-cluster, leads-eqref | benign ever alarmed | 0.236 | 0.144 | -0.0917 | -0.0887 | 12/0/0 | 0.000 (12) |
| knn-k1 vs leads-cluster, leads-eqref | attacks detected | 1.000 | 0.999 | -0.0008 | +0.0000 | 0/11/1 | 1.000 (1) |
| knn-k1 vs leads-cluster, leads-eqref | median delay, misses = never | 6,609 | 7,387 | +778 | +0 | 1/6/5 | 0.156 (6) |
| knn-k1 vs leads-cluster, leads-eqref | AUC@9.7k | 0.746 | 0.777 | +0.0313 | +0.0166 | 7/0/5 | 0.092 (12) |
| lof-k5 vs leads-cluster, isgad-dB | AUC (stream) | 0.944 | 0.813 | -0.1315 | -0.0680 | 2/0/10 | 0.005 (12) |
| lof-k5 vs leads-cluster, isgad-dB | mean prefix AUC (q >= 1,024) | 0.695 | 0.684 | -0.0113 | -0.0097 | 3/0/9 | 0.042 (12) |
| lof-k5 vs leads-cluster, isgad-dB | AUC (pre-compl.) | 0.786 | 0.779 | -0.0071 | -0.0129 | 5/0/7 | 0.301 (12) |
| lof-k5 vs leads-cluster, isgad-dB | FPR (pre-compl.) | 0.022 | 0.021 | -0.0015 | -0.0016 | 6/1/5 | 0.831 (11) |
| lof-k5 vs leads-cluster, isgad-dB | FPR (growing benign) | 0.025 | 0.027 | +0.0020 | +0.0018 | 6/0/6 | 0.569 (12) |
| lof-k5 vs leads-cluster, isgad-dB | benign ever alarmed | 0.254 | 0.205 | -0.0482 | -0.0373 | 12/0/0 | 0.000 (12) |
| lof-k5 vs leads-cluster, isgad-dB | attacks detected | 0.995 | 0.953 | -0.0417 | +0.0000 | 1/9/2 | 0.500 (3) |
| lof-k5 vs leads-cluster, isgad-dB | median delay, misses = never | 6,229 | 6,490 | +261 | +0 | 3/4/5 | 1.000 (8) |
| lof-k5 vs leads-cluster, isgad-dB | AUC@9.7k | 0.762 | 0.741 | -0.0206 | -0.0158 | 4/0/8 | 0.021 (12) |
| knn-k1 vs leads-cluster, isgad-dB | AUC (stream) | 0.944 | 0.937 | -0.0067 | +0.0092 | 10/0/2 | 0.204 (12) |
| knn-k1 vs leads-cluster, isgad-dB | mean prefix AUC (q >= 1,024) | 0.695 | 0.697 | +0.0013 | +0.0021 | 8/0/4 | 0.301 (12) |
| knn-k1 vs leads-cluster, isgad-dB | AUC (pre-compl.) | 0.786 | 0.784 | -0.0024 | -0.0028 | 6/0/6 | 0.622 (12) |
| knn-k1 vs leads-cluster, isgad-dB | FPR (pre-compl.) | 0.022 | 0.017 | -0.0048 | -0.0032 | 7/0/5 | 0.301 (12) |
| knn-k1 vs leads-cluster, isgad-dB | FPR (growing benign) | 0.025 | 0.020 | -0.0046 | -0.0057 | 8/0/4 | 0.077 (12) |
| knn-k1 vs leads-cluster, isgad-dB | benign ever alarmed | 0.254 | 0.153 | -0.1009 | -0.0907 | 12/0/0 | 0.000 (12) |
| knn-k1 vs leads-cluster, isgad-dB | attacks detected | 0.995 | 0.955 | -0.0396 | +0.0000 | 0/10/2 | 0.500 (2) |
| knn-k1 vs leads-cluster, isgad-dB | median delay, misses = never | 6,229 | 6,593 | +365 | +0 | 2/7/3 | 1.000 (5) |
| knn-k1 vs leads-cluster, isgad-dB | AUC@9.7k | 0.762 | 0.744 | -0.0177 | -0.0108 | 3/0/9 | 0.034 (12) |
| lof-k5 vs leads-cluster, isgad-dBplus | AUC (stream) | 0.914 | 0.901 | -0.0123 | -0.0033 | 6/0/6 | 0.791 (12) |
| lof-k5 vs leads-cluster, isgad-dBplus | mean prefix AUC (q >= 1,024) | 0.660 | 0.657 | -0.0031 | -0.0026 | 3/0/9 | 0.042 (12) |
| lof-k5 vs leads-cluster, isgad-dBplus | AUC (pre-compl.) | 0.766 | 0.763 | -0.0028 | -0.0042 | 5/0/7 | 0.519 (12) |
| lof-k5 vs leads-cluster, isgad-dBplus | FPR (pre-compl.) | 0.018 | 0.017 | -0.0005 | +0.0040 | 5/0/7 | 0.569 (12) |
| lof-k5 vs leads-cluster, isgad-dBplus | FPR (growing benign) | 0.028 | 0.030 | +0.0018 | +0.0010 | 5/0/7 | 0.470 (12) |
| lof-k5 vs leads-cluster, isgad-dBplus | benign ever alarmed | 0.224 | 0.212 | -0.0121 | +0.0000 | 5/2/5 | 0.422 (10) |
| lof-k5 vs leads-cluster, isgad-dBplus | attacks detected | 0.855 | 0.900 | +0.0454 | +0.0100 | 8/2/2 | 0.189 (10) |
| lof-k5 vs leads-cluster, isgad-dBplus | median delay, misses = never | 8,227 | 7,754 | -473 | +0 | 5/5/2 | 0.578 (7) |
| lof-k5 vs leads-cluster, isgad-dBplus | AUC@9.7k | 0.763 | 0.745 | -0.0179 | -0.0170 | 0/0/12 | 0.000 (12) |
| knn-k1 vs leads-cluster, isgad-dBplus | AUC (stream) | 0.914 | 0.960 | +0.0469 | +0.0146 | 11/0/1 | 0.001 (12) |
| knn-k1 vs leads-cluster, isgad-dBplus | mean prefix AUC (q >= 1,024) | 0.660 | 0.671 | +0.0104 | +0.0126 | 9/0/3 | 0.007 (12) |
| knn-k1 vs leads-cluster, isgad-dBplus | AUC (pre-compl.) | 0.766 | 0.785 | +0.0188 | +0.0211 | 10/0/2 | 0.021 (12) |
| knn-k1 vs leads-cluster, isgad-dBplus | FPR (pre-compl.) | 0.018 | 0.014 | -0.0034 | -0.0037 | 8/2/2 | 0.105 (10) |
| knn-k1 vs leads-cluster, isgad-dBplus | FPR (growing benign) | 0.028 | 0.019 | -0.0088 | -0.0066 | 10/0/2 | 0.009 (12) |
| knn-k1 vs leads-cluster, isgad-dBplus | benign ever alarmed | 0.224 | 0.161 | -0.0627 | -0.0507 | 8/2/2 | 0.010 (10) |
| knn-k1 vs leads-cluster, isgad-dBplus | attacks detected | 0.855 | 0.937 | +0.0821 | +0.0100 | 9/2/1 | 0.035 (10) |
| knn-k1 vs leads-cluster, isgad-dBplus | median delay, misses = never | 8,227 | 7,259 | -968 | +0 | 5/5/2 | 0.234 (7) |
| knn-k1 vs leads-cluster, isgad-dBplus | AUC@9.7k | 0.763 | 0.789 | +0.0261 | +0.0208 | 7/0/5 | 0.092 (12) |
| lof-k5 vs leads-cluster, concat | AUC (stream) | 0.934 | 0.962 | +0.0279 | +0.0138 | 9/0/3 | 0.016 (12) |
| lof-k5 vs leads-cluster, concat | mean prefix AUC (q >= 1,024) | 0.709 | 0.714 | +0.0050 | +0.0067 | 8/0/4 | 0.301 (12) |
| lof-k5 vs leads-cluster, concat | AUC (pre-compl.) | 0.804 | 0.807 | +0.0026 | +0.0026 | 7/0/5 | 0.470 (12) |
| lof-k5 vs leads-cluster, concat | FPR (pre-compl.) | 0.013 | 0.007 | -0.0059 | +0.0000 | 5/4/3 | 0.312 (8) |
| lof-k5 vs leads-cluster, concat | FPR (growing benign) | 0.032 | 0.023 | -0.0098 | -0.0040 | 8/0/4 | 0.110 (12) |
| lof-k5 vs leads-cluster, concat | benign ever alarmed | 0.256 | 0.181 | -0.0751 | -0.0433 | 9/1/2 | 0.011 (11) |
| lof-k5 vs leads-cluster, concat | attacks detected | 1.000 | 1.000 | +0.0000 | +0.0000 | 0/12/0 | - |
| lof-k5 vs leads-cluster, concat | median delay, misses = never | 5,614 | 6,208 | +595 | +0 | 1/6/5 | 0.375 (6) |
| lof-k5 vs leads-cluster, concat | AUC@9.7k | 0.768 | 0.796 | +0.0271 | +0.0141 | 8/0/4 | 0.110 (12) |
| knn-k1 vs leads-cluster, concat | AUC (stream) | 0.934 | 0.958 | +0.0237 | +0.0035 | 8/0/4 | 0.129 (12) |
| knn-k1 vs leads-cluster, concat | mean prefix AUC (q >= 1,024) | 0.709 | 0.712 | +0.0039 | +0.0058 | 7/0/5 | 0.424 (12) |
| knn-k1 vs leads-cluster, concat | AUC (pre-compl.) | 0.804 | 0.810 | +0.0062 | +0.0073 | 8/0/4 | 0.233 (12) |
| knn-k1 vs leads-cluster, concat | FPR (pre-compl.) | 0.013 | 0.007 | -0.0052 | +0.0000 | 4/5/3 | 0.297 (7) |
| knn-k1 vs leads-cluster, concat | FPR (growing benign) | 0.032 | 0.021 | -0.0118 | -0.0081 | 11/0/1 | 0.005 (12) |
| knn-k1 vs leads-cluster, concat | benign ever alarmed | 0.256 | 0.157 | -0.0994 | -0.0587 | 11/1/0 | 0.001 (11) |
| knn-k1 vs leads-cluster, concat | attacks detected | 1.000 | 0.982 | -0.0179 | +0.0000 | 0/11/1 | 1.000 (1) |
| knn-k1 vs leads-cluster, concat | median delay, misses = never | 5,614 | 6,381 | +768 | +0 | 0/9/3 | 0.250 (3) |
| knn-k1 vs leads-cluster, concat | AUC@9.7k | 0.768 | 0.793 | +0.0241 | +0.0188 | 7/0/5 | 0.176 (12) |

### Best against best (A = LEADS side, B = ISGAD side, each picked on the 12-setting mean of AUC (stream) at seed 23 unless stated)

The selection is made on the test results. It favours the ISGAD side, which picks among 8 cells (d_B / d_B+ x 4 detectors) against 2 (LEADS's own detectors) or 4 (LEADS's vectors x 4 detectors): an ISGAD loss here is conservative, an ISGAD gain optimistic.

| comparison | metric | A | B | mean B - A | median B - A | W/T/L (B) | p (n non-zero) |
|---|---|---|---|---|---|---|---|
| LEADS method (own stage-wise detectors) vs best ISGAD cell: leads x leads-cluster vs isgad-dBplus x knn-k1 | AUC (stream) | 0.969 | 0.960 | -0.0085 | +0.0025 | 7/0/5 | 0.519 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell: leads x leads-cluster vs isgad-dBplus x knn-k1 | mean prefix AUC (q >= 1,024) | 0.705 | 0.671 | -0.0347 | +0.0035 | 8/0/4 | 0.791 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell: leads x leads-cluster vs isgad-dBplus x knn-k1 | AUC (pre-compl.) | 0.797 | 0.785 | -0.0127 | +0.0127 | 8/0/4 | 0.910 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell: leads x leads-cluster vs isgad-dBplus x knn-k1 | FPR (pre-compl.) | 0.005 | 0.014 | +0.0095 | +0.0049 | 2/1/9 | 0.019 (11) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell: leads x leads-cluster vs isgad-dBplus x knn-k1 | FPR (growing benign) | 0.016 | 0.019 | +0.0029 | +0.0034 | 5/0/7 | 0.519 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell: leads x leads-cluster vs isgad-dBplus x knn-k1 | benign ever alarmed | 0.204 | 0.161 | -0.0429 | -0.0467 | 9/0/3 | 0.017 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell: leads x leads-cluster vs isgad-dBplus x knn-k1 | attacks detected | 1.000 | 0.937 | -0.0633 | -0.0100 | 0/4/8 | 0.008 (8) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell: leads x leads-cluster vs isgad-dBplus x knn-k1 | median delay, misses = never | 6,674 | 7,259 | +586 | +0 | 5/3/4 | 0.562 (9) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell: leads x leads-cluster vs isgad-dBplus x knn-k1 | AUC@9.7k | 0.733 | 0.789 | +0.0554 | +0.0586 | 10/0/2 | 0.042 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell: leads x leads-cluster vs isgad-dBplus x knn-k1 | final AUC | 0.993 | 0.984 | -0.0091 | +0.0026 | 7/0/5 | 0.970 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell: leads x leads-cluster vs isgad-dBplus x knn-k1 | AUC | 1.000 | 0.990 | -0.0090 | -0.0034 | 1/5/6 | 0.031 (7) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell: leads x lof-k5 vs isgad-dBplus x knn-k1 | AUC (stream) | 0.976 | 0.960 | -0.0151 | -0.0076 | 1/0/11 | 0.001 (12) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell: leads x lof-k5 vs isgad-dBplus x knn-k1 | mean prefix AUC (q >= 1,024) | 0.709 | 0.671 | -0.0379 | +0.0083 | 8/0/4 | 0.850 (12) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell: leads x lof-k5 vs isgad-dBplus x knn-k1 | AUC (pre-compl.) | 0.801 | 0.785 | -0.0169 | +0.0174 | 8/0/4 | 0.733 (12) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell: leads x lof-k5 vs isgad-dBplus x knn-k1 | FPR (pre-compl.) | 0.005 | 0.014 | +0.0092 | +0.0063 | 2/1/9 | 0.019 (11) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell: leads x lof-k5 vs isgad-dBplus x knn-k1 | FPR (growing benign) | 0.014 | 0.019 | +0.0054 | +0.0075 | 3/0/9 | 0.077 (12) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell: leads x lof-k5 vs isgad-dBplus x knn-k1 | benign ever alarmed | 0.151 | 0.161 | +0.0101 | +0.0144 | 3/2/7 | 0.445 (10) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell: leads x lof-k5 vs isgad-dBplus x knn-k1 | attacks detected | 1.000 | 0.937 | -0.0633 | -0.0100 | 0/4/8 | 0.008 (8) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell: leads x lof-k5 vs isgad-dBplus x knn-k1 | median delay, misses = never | 6,854 | 7,259 | +405 | -812 | 6/2/4 | 0.541 (10) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell: leads x lof-k5 vs isgad-dBplus x knn-k1 | AUC@9.7k | 0.787 | 0.789 | +0.0019 | +0.0688 | 9/0/3 | 0.677 (12) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell: leads x lof-k5 vs isgad-dBplus x knn-k1 | final AUC | 0.992 | 0.984 | -0.0075 | -0.0015 | 4/0/8 | 0.233 (12) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell: leads x lof-k5 vs isgad-dBplus x knn-k1 | AUC | 1.000 | 0.990 | -0.0094 | -0.0030 | 0/6/6 | 0.031 (6) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD: leads x leads-oof vs isgad-dB x leads-cluster | AUC (stream) | 0.931 | 0.944 | +0.0131 | -0.0004 | 6/0/6 | 0.970 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD: leads x leads-oof vs isgad-dB x leads-cluster | mean prefix AUC (q >= 1,024) | 0.706 | 0.695 | -0.0110 | -0.0053 | 5/0/7 | 0.266 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD: leads x leads-oof vs isgad-dB x leads-cluster | AUC (pre-compl.) | 0.799 | 0.786 | -0.0128 | -0.0145 | 4/0/8 | 0.204 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD: leads x leads-oof vs isgad-dB x leads-cluster | FPR (pre-compl.) | 0.009 | 0.022 | +0.0129 | +0.0119 | 3/1/8 | 0.024 (11) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD: leads x leads-oof vs isgad-dB x leads-cluster | FPR (growing benign) | 0.021 | 0.025 | +0.0044 | +0.0037 | 4/0/8 | 0.233 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD: leads x leads-oof vs isgad-dB x leads-cluster | benign ever alarmed | 0.218 | 0.254 | +0.0358 | +0.0267 | 3/1/8 | 0.131 (11) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD: leads x leads-oof vs isgad-dB x leads-cluster | attacks detected | 0.998 | 0.995 | -0.0033 | +0.0000 | 1/8/3 | 0.250 (4) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD: leads x leads-oof vs isgad-dB x leads-cluster | median delay, misses = never | 6,362 | 6,229 | -133 | +0 | 3/5/4 | 0.781 (7) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD: leads x leads-oof vs isgad-dB x leads-cluster | AUC@9.7k | 0.751 | 0.762 | +0.0103 | +0.0344 | 8/0/4 | 0.569 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD: leads x leads-oof vs isgad-dB x leads-cluster | final AUC | 0.950 | 0.965 | +0.0156 | -0.0035 | 6/0/6 | 0.910 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD: leads x leads-oof vs isgad-dB x leads-cluster | AUC | 1.000 | 0.935 | -0.0645 | -0.0683 | 0/0/12 | 0.000 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell (equal reference sets): leads-eqref x leads-cluster vs isgad-dBplus x knn-k1 | AUC (stream) | 0.962 | 0.960 | -0.0011 | +0.0065 | 7/0/5 | 0.677 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell (equal reference sets): leads-eqref x leads-cluster vs isgad-dBplus x knn-k1 | mean prefix AUC (q >= 1,024) | 0.708 | 0.671 | -0.0377 | +0.0031 | 7/0/5 | 0.850 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell (equal reference sets): leads-eqref x leads-cluster vs isgad-dBplus x knn-k1 | AUC (pre-compl.) | 0.799 | 0.785 | -0.0141 | +0.0120 | 8/0/4 | 0.910 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell (equal reference sets): leads-eqref x leads-cluster vs isgad-dBplus x knn-k1 | FPR (pre-compl.) | 0.007 | 0.014 | +0.0079 | +0.0041 | 2/1/9 | 0.024 (11) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell (equal reference sets): leads-eqref x leads-cluster vs isgad-dBplus x knn-k1 | FPR (growing benign) | 0.027 | 0.019 | -0.0076 | -0.0063 | 8/0/4 | 0.151 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell (equal reference sets): leads-eqref x leads-cluster vs isgad-dBplus x knn-k1 | benign ever alarmed | 0.236 | 0.161 | -0.0747 | -0.0767 | 8/1/3 | 0.013 (11) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell (equal reference sets): leads-eqref x leads-cluster vs isgad-dBplus x knn-k1 | attacks detected | 1.000 | 0.937 | -0.0633 | -0.0100 | 0/4/8 | 0.008 (8) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell (equal reference sets): leads-eqref x leads-cluster vs isgad-dBplus x knn-k1 | median delay, misses = never | 6,609 | 7,259 | +650 | +0 | 5/3/4 | 0.402 (9) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell (equal reference sets): leads-eqref x leads-cluster vs isgad-dBplus x knn-k1 | AUC@9.7k | 0.746 | 0.789 | +0.0430 | +0.0561 | 9/0/3 | 0.204 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell (equal reference sets): leads-eqref x leads-cluster vs isgad-dBplus x knn-k1 | final AUC | 0.984 | 0.984 | +0.0001 | +0.0057 | 10/0/2 | 0.233 (12) |
| LEADS method (own stage-wise detectors) vs best ISGAD cell (equal reference sets): leads-eqref x leads-cluster vs isgad-dBplus x knn-k1 | AUC | 0.999 | 0.990 | -0.0089 | -0.0034 | 1/5/6 | 0.031 (7) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell (equal reference sets): leads-eqref x lof-k5 vs isgad-dBplus x knn-k1 | AUC (stream) | 0.963 | 0.960 | -0.0029 | -0.0058 | 4/0/8 | 0.176 (12) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell (equal reference sets): leads-eqref x lof-k5 vs isgad-dBplus x knn-k1 | mean prefix AUC (q >= 1,024) | 0.709 | 0.671 | -0.0379 | +0.0082 | 8/0/4 | 0.850 (12) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell (equal reference sets): leads-eqref x lof-k5 vs isgad-dBplus x knn-k1 | AUC (pre-compl.) | 0.802 | 0.785 | -0.0173 | +0.0185 | 8/0/4 | 0.791 (12) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell (equal reference sets): leads-eqref x lof-k5 vs isgad-dBplus x knn-k1 | FPR (pre-compl.) | 0.007 | 0.014 | +0.0079 | +0.0063 | 3/1/8 | 0.054 (11) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell (equal reference sets): leads-eqref x lof-k5 vs isgad-dBplus x knn-k1 | FPR (growing benign) | 0.022 | 0.019 | -0.0027 | +0.0018 | 5/0/7 | 0.910 (12) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell (equal reference sets): leads-eqref x lof-k5 vs isgad-dBplus x knn-k1 | benign ever alarmed | 0.186 | 0.161 | -0.0247 | -0.0033 | 6/3/3 | 0.375 (9) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell (equal reference sets): leads-eqref x lof-k5 vs isgad-dBplus x knn-k1 | attacks detected | 1.000 | 0.937 | -0.0629 | -0.0100 | 0/4/8 | 0.008 (8) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell (equal reference sets): leads-eqref x lof-k5 vs isgad-dBplus x knn-k1 | median delay, misses = never | 6,630 | 7,259 | +629 | +0 | 5/2/5 | 0.471 (10) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell (equal reference sets): leads-eqref x lof-k5 vs isgad-dBplus x knn-k1 | AUC@9.7k | 0.784 | 0.789 | +0.0050 | +0.0689 | 9/0/3 | 0.677 (12) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell (equal reference sets): leads-eqref x lof-k5 vs isgad-dBplus x knn-k1 | final AUC | 0.980 | 0.984 | +0.0042 | +0.0015 | 6/0/6 | 0.569 (12) |
| best LEADS-vector cell (4 detectors) vs best ISGAD cell (equal reference sets): leads-eqref x lof-k5 vs isgad-dBplus x knn-k1 | AUC | 1.000 | 0.990 | -0.0095 | -0.0034 | 1/5/6 | 0.031 (7) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD (equal reference sets): leads-eqref x leads-cluster vs isgad-dB x leads-cluster | AUC (stream) | 0.962 | 0.944 | -0.0174 | -0.0005 | 5/0/7 | 0.380 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD (equal reference sets): leads-eqref x leads-cluster vs isgad-dB x leads-cluster | mean prefix AUC (q >= 1,024) | 0.708 | 0.695 | -0.0129 | -0.0079 | 3/0/9 | 0.092 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD (equal reference sets): leads-eqref x leads-cluster vs isgad-dB x leads-cluster | AUC (pre-compl.) | 0.799 | 0.786 | -0.0124 | -0.0190 | 3/0/9 | 0.151 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD (equal reference sets): leads-eqref x leads-cluster vs isgad-dB x leads-cluster | FPR (pre-compl.) | 0.007 | 0.022 | +0.0157 | +0.0160 | 1/1/10 | 0.005 (11) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD (equal reference sets): leads-eqref x leads-cluster vs isgad-dB x leads-cluster | FPR (growing benign) | 0.027 | 0.025 | -0.0016 | +0.0033 | 5/0/7 | 0.791 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD (equal reference sets): leads-eqref x leads-cluster vs isgad-dB x leads-cluster | benign ever alarmed | 0.236 | 0.254 | +0.0177 | +0.0267 | 2/0/10 | 0.196 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD (equal reference sets): leads-eqref x leads-cluster vs isgad-dB x leads-cluster | attacks detected | 1.000 | 0.995 | -0.0050 | +0.0000 | 0/9/3 | 0.250 (3) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD (equal reference sets): leads-eqref x leads-cluster vs isgad-dB x leads-cluster | median delay, misses = never | 6,609 | 6,229 | -380 | +0 | 2/9/1 | 0.500 (3) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD (equal reference sets): leads-eqref x leads-cluster vs isgad-dB x leads-cluster | AUC@9.7k | 0.746 | 0.762 | +0.0161 | +0.0205 | 7/0/5 | 0.519 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD (equal reference sets): leads-eqref x leads-cluster vs isgad-dB x leads-cluster | final AUC | 0.984 | 0.965 | -0.0189 | +0.0003 | 6/0/6 | 0.622 (12) |
| selection on AUC (pre-compl.): LEADS own vs ISGAD (equal reference sets): leads-eqref x leads-cluster vs isgad-dB x leads-cluster | AUC | 0.999 | 0.935 | -0.0644 | -0.0676 | 0/0/12 | 0.000 (12) |

### The published LEADS detector (A = LEADS original, LEADS's own runs) against every ISGAD cell (B)

| comparison | metric | A | B | mean B - A | median B - A | W/T/L (B) | p (n non-zero) |
|---|---|---|---|---|---|---|---|
| isgad-dB x leads-cluster vs LEADS original | AUC (stream) | 0.932 | 0.944 | +0.0121 | +0.0223 | 8/0/4 | 0.301 (12) |
| isgad-dB x leads-cluster vs LEADS original | AUC (pre-compl.) | 0.630 | 0.786 | +0.1566 | +0.1439 | 12/0/0 | 0.000 (12) |
| isgad-dB x leads-cluster vs LEADS original | FPR (pre-compl.) | 1.000 | 0.022 | -0.9777 | -0.9832 | 12/0/0 | 0.000 (12) |
| isgad-dB x leads-cluster vs LEADS original | FPR (growing benign) | 0.526 | 0.025 | -0.5011 | -0.5007 | 12/0/0 | 0.000 (12) |
| isgad-dB x leads-cluster vs LEADS original | benign ever alarmed | 1.000 | 0.254 | -0.7464 | -0.7667 | 12/0/0 | 0.000 (12) |
| isgad-dB x leads-cluster vs LEADS original | attacks detected | 1.000 | 0.995 | -0.0050 | +0.0000 | 0/9/3 | 0.250 (3) |
| isgad-dB x leads-cluster vs LEADS original | mean prefix AUC (q >= 1,024) | 0.577 | 0.695 | +0.1184 | +0.1163 | 12/0/0 | 0.000 (12) |
| isgad-dB x leads-cluster vs LEADS original | final AUC | 1.000 | 0.965 | -0.0342 | -0.0217 | 0/0/12 | 0.000 (12) |
| isgad-dB x leads-oof vs LEADS original | AUC (stream) | 0.932 | 0.932 | +0.0004 | +0.0160 | 8/0/4 | 0.301 (12) |
| isgad-dB x leads-oof vs LEADS original | AUC (pre-compl.) | 0.630 | 0.777 | +0.1476 | +0.1420 | 12/0/0 | 0.000 (12) |
| isgad-dB x leads-oof vs LEADS original | FPR (pre-compl.) | 1.000 | 0.023 | -0.9764 | -0.9852 | 12/0/0 | 0.000 (12) |
| isgad-dB x leads-oof vs LEADS original | FPR (growing benign) | 0.526 | 0.028 | -0.4980 | -0.4990 | 12/0/0 | 0.000 (12) |
| isgad-dB x leads-oof vs LEADS original | benign ever alarmed | 1.000 | 0.241 | -0.7591 | -0.7744 | 12/0/0 | 0.000 (12) |
| isgad-dB x leads-oof vs LEADS original | attacks detected | 1.000 | 0.922 | -0.0775 | +0.0000 | 0/9/3 | 0.250 (3) |
| isgad-dB x leads-oof vs LEADS original | mean prefix AUC (q >= 1,024) | 0.577 | 0.693 | +0.1158 | +0.1131 | 12/0/0 | 0.000 (12) |
| isgad-dB x leads-oof vs LEADS original | final AUC | 1.000 | 0.950 | -0.0492 | -0.0284 | 0/0/12 | 0.000 (12) |
| isgad-dB x lof-k5 vs LEADS original | AUC (stream) | 0.932 | 0.813 | -0.1194 | -0.0578 | 4/0/8 | 0.052 (12) |
| isgad-dB x lof-k5 vs LEADS original | AUC (pre-compl.) | 0.630 | 0.779 | +0.1495 | +0.1477 | 12/0/0 | 0.000 (12) |
| isgad-dB x lof-k5 vs LEADS original | FPR (pre-compl.) | 1.000 | 0.021 | -0.9792 | -0.9840 | 12/0/0 | 0.000 (12) |
| isgad-dB x lof-k5 vs LEADS original | FPR (growing benign) | 0.526 | 0.027 | -0.4990 | -0.5051 | 12/0/0 | 0.000 (12) |
| isgad-dB x lof-k5 vs LEADS original | benign ever alarmed | 1.000 | 0.205 | -0.7946 | -0.8000 | 12/0/0 | 0.000 (12) |
| isgad-dB x lof-k5 vs LEADS original | attacks detected | 1.000 | 0.953 | -0.0467 | +0.0000 | 0/9/3 | 0.250 (3) |
| isgad-dB x lof-k5 vs LEADS original | mean prefix AUC (q >= 1,024) | 0.577 | 0.684 | +0.1071 | +0.1091 | 12/0/0 | 0.000 (12) |
| isgad-dB x lof-k5 vs LEADS original | final AUC | 1.000 | 0.817 | -0.1822 | -0.1067 | 0/0/12 | 0.000 (12) |
| isgad-dB x knn-k1 vs LEADS original | AUC (stream) | 0.932 | 0.937 | +0.0054 | +0.0266 | 8/0/4 | 0.110 (12) |
| isgad-dB x knn-k1 vs LEADS original | AUC (pre-compl.) | 0.630 | 0.784 | +0.1542 | +0.1401 | 12/0/0 | 0.000 (12) |
| isgad-dB x knn-k1 vs LEADS original | FPR (pre-compl.) | 1.000 | 0.017 | -0.9825 | -0.9847 | 12/0/0 | 0.000 (12) |
| isgad-dB x knn-k1 vs LEADS original | FPR (growing benign) | 0.526 | 0.020 | -0.5057 | -0.5080 | 12/0/0 | 0.000 (12) |
| isgad-dB x knn-k1 vs LEADS original | benign ever alarmed | 1.000 | 0.153 | -0.8472 | -0.8567 | 12/0/0 | 0.000 (12) |
| isgad-dB x knn-k1 vs LEADS original | attacks detected | 1.000 | 0.955 | -0.0446 | +0.0000 | 0/9/3 | 0.250 (3) |
| isgad-dB x knn-k1 vs LEADS original | mean prefix AUC (q >= 1,024) | 0.577 | 0.697 | +0.1197 | +0.1191 | 12/0/0 | 0.000 (12) |
| isgad-dB x knn-k1 vs LEADS original | final AUC | 1.000 | 0.956 | -0.0434 | -0.0028 | 1/0/11 | 0.009 (12) |
| isgad-dBplus x leads-cluster vs LEADS original | AUC (stream) | 0.932 | 0.914 | -0.0185 | +0.0194 | 8/0/4 | 0.204 (12) |
| isgad-dBplus x leads-cluster vs LEADS original | AUC (pre-compl.) | 0.630 | 0.766 | +0.1362 | +0.1190 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x leads-cluster vs LEADS original | FPR (pre-compl.) | 1.000 | 0.018 | -0.9821 | -0.9818 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x leads-cluster vs LEADS original | FPR (growing benign) | 0.526 | 0.028 | -0.4983 | -0.4983 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x leads-cluster vs LEADS original | benign ever alarmed | 1.000 | 0.224 | -0.7761 | -0.8120 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x leads-cluster vs LEADS original | attacks detected | 1.000 | 0.855 | -0.1454 | -0.0200 | 0/2/10 | 0.002 (10) |
| isgad-dBplus x leads-cluster vs LEADS original | mean prefix AUC (q >= 1,024) | 0.577 | 0.660 | +0.0833 | +0.0960 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x leads-cluster vs LEADS original | final AUC | 1.000 | 0.939 | -0.0607 | -0.0155 | 0/0/12 | 0.000 (12) |
| isgad-dBplus x leads-oof vs LEADS original | AUC (stream) | 0.932 | 0.949 | +0.0174 | +0.0256 | 10/0/2 | 0.042 (12) |
| isgad-dBplus x leads-oof vs LEADS original | AUC (pre-compl.) | 0.630 | 0.776 | +0.1465 | +0.1389 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x leads-oof vs LEADS original | FPR (pre-compl.) | 1.000 | 0.016 | -0.9842 | -0.9845 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x leads-oof vs LEADS original | FPR (growing benign) | 0.526 | 0.025 | -0.5007 | -0.5043 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x leads-oof vs LEADS original | benign ever alarmed | 1.000 | 0.188 | -0.8123 | -0.8200 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x leads-oof vs LEADS original | attacks detected | 1.000 | 0.921 | -0.0792 | -0.0150 | 0/3/9 | 0.004 (9) |
| isgad-dBplus x leads-oof vs LEADS original | mean prefix AUC (q >= 1,024) | 0.577 | 0.665 | +0.0878 | +0.0998 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x leads-oof vs LEADS original | final AUC | 1.000 | 0.977 | -0.0224 | -0.0081 | 1/0/11 | 0.001 (12) |
| isgad-dBplus x lof-k5 vs LEADS original | AUC (stream) | 0.932 | 0.901 | -0.0308 | +0.0133 | 7/0/5 | 0.970 (12) |
| isgad-dBplus x lof-k5 vs LEADS original | AUC (pre-compl.) | 0.630 | 0.763 | +0.1334 | +0.1227 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x lof-k5 vs LEADS original | FPR (pre-compl.) | 1.000 | 0.017 | -0.9826 | -0.9835 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x lof-k5 vs LEADS original | FPR (growing benign) | 0.526 | 0.030 | -0.4965 | -0.4954 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x lof-k5 vs LEADS original | benign ever alarmed | 1.000 | 0.212 | -0.7881 | -0.8133 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x lof-k5 vs LEADS original | attacks detected | 1.000 | 0.900 | -0.1000 | -0.0175 | 0/3/9 | 0.004 (9) |
| isgad-dBplus x lof-k5 vs LEADS original | mean prefix AUC (q >= 1,024) | 0.577 | 0.657 | +0.0801 | +0.0928 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x lof-k5 vs LEADS original | final AUC | 1.000 | 0.914 | -0.0860 | -0.0249 | 0/0/12 | 0.000 (12) |
| isgad-dBplus x knn-k1 vs LEADS original | AUC (stream) | 0.932 | 0.960 | +0.0284 | +0.0321 | 10/0/2 | 0.021 (12) |
| isgad-dBplus x knn-k1 vs LEADS original | AUC (pre-compl.) | 0.630 | 0.785 | +0.1550 | +0.1456 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x knn-k1 vs LEADS original | FPR (pre-compl.) | 1.000 | 0.014 | -0.9855 | -0.9884 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x knn-k1 vs LEADS original | FPR (growing benign) | 0.526 | 0.019 | -0.5071 | -0.5082 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x knn-k1 vs LEADS original | benign ever alarmed | 1.000 | 0.161 | -0.8388 | -0.8367 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x knn-k1 vs LEADS original | attacks detected | 1.000 | 0.937 | -0.0633 | -0.0100 | 0/4/8 | 0.008 (8) |
| isgad-dBplus x knn-k1 vs LEADS original | mean prefix AUC (q >= 1,024) | 0.577 | 0.671 | +0.0937 | +0.1107 | 12/0/0 | 0.000 (12) |
| isgad-dBplus x knn-k1 vs LEADS original | final AUC | 1.000 | 0.984 | -0.0152 | -0.0016 | 1/0/11 | 0.009 (12) |

## (d) Representation or detector?

2 x 2 on the 12-setting means: representation (LEADS vectors / isgad-dB) x detector family (LEADS detectors = mean of the per-cluster and OOF stage-wise k-medoids cells; ISGAD detectors = mean of the LOF k=5 and kNN k=1 cells). rep effect = mean over the two families of (d_B - LEADS); detector effect = mean over the two representations of (ISGAD - LEADS); interaction = (d_B: ISGAD - LEADS) - (LEADS: ISGAD - LEADS). Last column: share of the sum of squares of the 4 x 4 grid of cell means (LEADS, d_B, d_B+, concat x the 4 detectors). Two readings: with the LEADS cells as run (all training graphs in the reference sets) and with equal reference sets (leads-eqref). Each detector family was designed for its own representation (LEADS's k-medoids for the LEADS embedding, ISGAD's LOF / kNN on ISGAD's features, kNN k = 1 chosen on StreamSpot ablations), so the split is not a clean measure of either factor.

| LEADS cells | metric | LEADS vec., LEADS det. | LEADS vec., ISGAD det. | d_B, LEADS det. | d_B, ISGAD det. | rep effect (d_B - LEADS) | detector effect (ISGAD - LEADS) | interaction | SS share rep / det / inter |
|---|---|---|---|---|---|---|---|---|---|
| leads | AUC (stream) | 0.950 | 0.970 | 0.938 | 0.875 | -0.0534 | -0.0215 | -0.0833 | 29% / 17% / 54% |
| leads | mean prefix AUC (q >= 1,024) | 0.706 | 0.711 | 0.694 | 0.690 | -0.0162 | +0.0008 | -0.0090 | 95% / 2% / 2% |
| leads | AUC (pre-compl.) | 0.798 | 0.806 | 0.782 | 0.781 | -0.0206 | +0.0038 | -0.0082 | 86% / 7% / 7% |
| leads | FPR (pre-compl.) | 0.007 | 0.006 | 0.023 | 0.019 | +0.0144 | -0.0024 | -0.0027 | 89% / 5% / 6% |
| leads | FPR (growing benign) | 0.018 | 0.013 | 0.027 | 0.024 | +0.0096 | -0.0042 | +0.0027 | 56% / 30% / 15% |
| leads | benign ever alarmed | 0.211 | 0.135 | 0.247 | 0.179 | +0.0400 | -0.0719 | +0.0075 | 15% / 72% / 13% |
| leads | median delay, misses = never | 6,518 | 7,121 | 6,083 | 6,542 | -507 | +531 | -144 | 60% / 3% / 37% |
| leads | AUC@9.7k | 0.742 | 0.781 | 0.756 | 0.743 | -0.0123 | +0.0126 | -0.0523 | 33% / 13% / 53% |
| leads | AUC | 1.000 | 1.000 | 0.935 | 0.990 | -0.0369 | +0.0277 | +0.0551 | 40% / 34% / 26% |
| leads-eqref | AUC (stream) | 0.944 | 0.955 | 0.938 | 0.875 | -0.0424 | -0.0260 | -0.0744 | 24% / 17% / 58% |
| leads-eqref | mean prefix AUC (q >= 1,024) | 0.708 | 0.711 | 0.694 | 0.690 | -0.0173 | -0.0004 | -0.0066 | 96% / 2% / 2% |
| leads-eqref | AUC (pre-compl.) | 0.799 | 0.807 | 0.782 | 0.781 | -0.0211 | +0.0040 | -0.0085 | 86% / 7% / 6% |
| leads-eqref | FPR (pre-compl.) | 0.007 | 0.007 | 0.023 | 0.019 | +0.0141 | -0.0022 | -0.0032 | 90% / 5% / 4% |
| leads-eqref | FPR (growing benign) | 0.027 | 0.023 | 0.027 | 0.024 | +0.0006 | -0.0035 | +0.0013 | 5% / 56% / 39% |
| leads-eqref | benign ever alarmed | 0.232 | 0.165 | 0.247 | 0.179 | +0.0145 | -0.0677 | -0.0009 | 3% / 85% / 12% |
| leads-eqref | median delay, misses = never | 6,450 | 7,009 | 6,083 | 6,542 | -417 | +509 | -99 | 59% / 3% / 38% |
| leads-eqref | AUC@9.7k | 0.751 | 0.780 | 0.756 | 0.743 | -0.0162 | +0.0080 | -0.0431 | 38% / 12% / 50% |
| leads-eqref | AUC | 0.999 | 1.000 | 0.935 | 0.990 | -0.0369 | +0.0279 | +0.0549 | 40% / 34% / 26% |

Representation effect (isgad-dB minus LEADS vectors) under each detector, 12-setting mean (W/T/L for isgad-dB, p (n non-zero)):

| LEADS cells | metric | LEADS stage-wise, per-cluster thr. | LEADS stage-wise, OOF thr. | ISGAD LOF k=5, OOF thr. | ISGAD kNN k=1, OOF thr. |
|---|---|---|---|---|---|
| leads | AUC (stream) | -0.0247 (2/0/10, p=0.009 (12)) | +0.0013 (5/0/7, p=0.677 (12)) | -0.1629 (2/0/10, p=0.002 (12)) | -0.0272 (4/0/8, p=0.092 (12)) |
| leads | mean prefix AUC (q >= 1,024) | -0.0100 (5/0/7, p=0.339 (12)) | -0.0135 (4/0/8, p=0.151 (12)) | -0.0244 (5/0/7, p=0.233 (12)) | -0.0170 (6/0/6, p=0.470 (12)) |
| leads | AUC (pre-compl.) | -0.0111 (4/0/8, p=0.266 (12)) | -0.0219 (4/0/8, p=0.129 (12)) | -0.0224 (7/0/5, p=0.424 (12)) | -0.0270 (3/0/9, p=0.042 (12)) |
| leads | FPR (pre-compl.) | +0.0173 (1/1/10, p=0.003 (11)) | +0.0142 (2/1/9, p=0.019 (11)) | +0.0154 (0/1/11, p=0.001 (11)) | +0.0106 (4/0/8, p=0.020 (12)) |
| leads | FPR (growing benign) | +0.0089 (1/0/11, p=0.009 (12)) | +0.0075 (4/0/8, p=0.092 (12)) | +0.0134 (1/0/11, p=0.002 (12)) | +0.0084 (1/0/11, p=0.001 (12)) |
| leads | benign ever alarmed | +0.0496 (1/0/11, p=0.001 (12)) | +0.0230 (4/0/8, p=0.470 (12)) | +0.0544 (1/0/11, p=0.003 (12)) | +0.0331 (1/1/10, p=0.012 (11)) |
| leads | median delay, misses = never | -445 (3/7/2, p=0.625 (5)) | -425 (5/4/3, p=0.547 (8)) | -365 (6/4/2, p=0.367 (8)) | -794 (6/4/2, p=0.336 (8)) |
| leads | AUC@9.7k | +0.0285 (9/0/3, p=0.151 (12)) | -0.0009 (8/0/4, p=0.791 (12)) | -0.0456 (6/0/6, p=0.339 (12)) | -0.0314 (5/0/7, p=0.791 (12)) |
| leads | AUC | -0.0645 (0/0/12, p=0.000 (12)) | -0.0645 (0/0/12, p=0.000 (12)) | -0.0056 (1/2/9, p=0.018 (10)) | -0.0132 (0/3/9, p=0.004 (9)) |
| leads-eqref | AUC (stream) | -0.0174 (5/0/7, p=0.380 (12)) | +0.0069 (6/0/6, p=0.970 (12)) | -0.1506 (2/0/10, p=0.005 (12)) | -0.0087 (6/0/6, p=0.470 (12)) |
| leads-eqref | mean prefix AUC (q >= 1,024) | -0.0129 (3/0/9, p=0.092 (12)) | -0.0152 (3/0/9, p=0.052 (12)) | -0.0244 (5/0/7, p=0.204 (12)) | -0.0168 (6/0/6, p=0.424 (12)) |
| leads-eqref | AUC (pre-compl.) | -0.0124 (3/0/9, p=0.151 (12)) | -0.0213 (3/0/9, p=0.077 (12)) | -0.0228 (7/0/5, p=0.424 (12)) | -0.0279 (3/0/9, p=0.034 (12)) |
| leads-eqref | FPR (pre-compl.) | +0.0157 (1/1/10, p=0.005 (11)) | +0.0157 (1/1/10, p=0.005 (11)) | +0.0141 (0/1/11, p=0.001 (11)) | +0.0108 (3/0/9, p=0.015 (12)) |
| leads-eqref | FPR (growing benign) | -0.0016 (5/0/7, p=0.791 (12)) | +0.0015 (6/0/6, p=0.733 (12)) | +0.0053 (1/0/11, p=0.009 (12)) | -0.0029 (4/0/8, p=0.677 (12)) |
| leads-eqref | benign ever alarmed | +0.0177 (2/0/10, p=0.196 (12)) | +0.0123 (6/0/6, p=0.718 (12)) | +0.0196 (4/0/8, p=0.233 (12)) | +0.0086 (3/1/8, p=0.331 (11)) |
| leads-eqref | median delay, misses = never | -380 (2/9/1, p=0.500 (3)) | -355 (3/6/3, p=0.500 (6)) | -141 (5/4/3, p=0.812 (8)) | -794 (6/4/2, p=0.336 (8)) |
| leads-eqref | AUC@9.7k | +0.0161 (7/0/5, p=0.519 (12)) | -0.0054 (6/0/6, p=0.910 (12)) | -0.0425 (5/0/7, p=0.339 (12)) | -0.0330 (5/0/7, p=0.677 (12)) |
| leads-eqref | AUC | -0.0644 (0/0/12, p=0.000 (12)) | -0.0644 (0/0/12, p=0.000 (12)) | -0.0056 (1/2/9, p=0.008 (10)) | -0.0134 (0/3/9, p=0.004 (9)) |

## (e) Attack families: misses and delays per setting (seed 23)

Per cell: median of the edges seen at the first alarm over the 100 graphs of the family, a graph never flagged counted as +inf ('never' when at least half of them are never flagged), and in brackets the number never flagged. Java graphs are flagged after about 4k edges by every cell; drive-by graphs after 1k to 28k. LEADS's pooled median (`median delay`) sits between the two families, so it drops when drive-by graphs are missed.


drive-by:

| setting | leads x leads-cluster | leads-eqref x leads-cluster | isgad-dB x leads-cluster | isgad-dBplus x leads-cluster | isgad-dB x knn-k1 | isgad-dBplus x knn-k1 | leads x lof-k5 | leads x knn-k1 |
|---|---|---|---|---|---|---|---|---|
| ALL_tau25 | 19,484 (0) | 19,484 (0) | 19,484 (0) | never (67) | 19,484 (0) | never (75) | 19,484 (0) | 19,484 (0) |
| ALL_tau50 | 19,484 (0) | 19,484 (0) | 19,484 (0) | 27,554 (4) | 19,484 (0) | 27,554 (3) | 19,484 (0) | 19,484 (0) |
| ALL_tau75 | 19,484 (0) | 19,484 (0) | 19,484 (0) | 27,554 (3) | 19,484 (0) | 19,484 (1) | 19,484 (0) | 19,484 (0) |
| GFC_tau25 | 1,218 (0) | 1,218 (0) | 1,218 (0) | 19,484 (2) | 1,218 (0) | 19,484 (0) | 1,218 (0) | 1,218 (0) |
| GFC_tau50 | 1,218 (0) | 1,218 (0) | 1,218 (0) | 19,484 (0) | 1,218 (0) | 19,484 (0) | 1,218 (0) | 1,218 (0) |
| GFC_tau75 | 1,218 (0) | 1,218 (0) | 1,218 (0) | 19,484 (0) | 1,218 (0) | 19,484 (0) | 1,218 (0) | 1,218 (0) |
| YDC_tau25 | 19,484 (0) | 19,484 (0) | 27,554 (4) | never (83) | never (98) | never (62) | 19,484 (0) | 19,484 (0) |
| YDC_tau50 | 19,484 (0) | 19,484 (0) | 27,554 (4) | never (88) | 27,554 (5) | 27,554 (4) | 19,484 (0) | 19,484 (0) |
| YDC_tau75 | 19,484 (0) | 19,484 (0) | 27,554 (4) | never (90) | 27,554 (4) | 27,554 (3) | 19,484 (0) | 19,484 (0) |
| YDG_tau25 | 19,484 (0) | 19,484 (0) | 19,484 (0) | 27,554 (4) | 19,484 (0) | 19,484 (3) | 19,484 (0) | 19,484 (0) |
| YDG_tau50 | 19,484 (0) | 19,484 (0) | 19,484 (0) | 27,554 (4) | 19,484 (0) | 19,484 (1) | 19,484 (0) | 19,484 (0) |
| YDG_tau75 | 19,484 (0) | 19,484 (0) | 19,484 (0) | 27,554 (4) | 19,484 (0) | 19,484 (0) | 19,484 (0) | 19,484 (0) |
| total missed | 0 | 0 | 12 | 349 | 107 | 152 | 0 | 0 |

java:

| setting | leads x leads-cluster | leads-eqref x leads-cluster | isgad-dB x leads-cluster | isgad-dBplus x leads-cluster | isgad-dB x knn-k1 | isgad-dBplus x knn-k1 | leads x lof-k5 | leads x knn-k1 |
|---|---|---|---|---|---|---|---|---|
| ALL_tau25 | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) |
| ALL_tau50 | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) |
| ALL_tau75 | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 5,793 (0) | 4,096 (0) |
| GFC_tau25 | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) |
| GFC_tau50 | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) |
| GFC_tau75 | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) |
| YDC_tau25 | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) |
| YDC_tau50 | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) |
| YDC_tau75 | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) |
| YDG_tau25 | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) |
| YDG_tau50 | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 5,793 (0) | 4,096 (0) |
| YDG_tau75 | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 4,096 (0) | 5,793 (0) | 4,096 (0) |
| total missed | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Per family, ISGAD-side cell (B) against LEADS x per-cluster (A) and against leads-eqref x per-cluster: settings where B flags the family earlier / at the same median / later (misses = never):

| comparison | Java median delay W/T/L | drive-by median delay W/T/L | median delay (misses = never) W/T/L | drive-by missed, mean diff (W/T/L) | flagged within 8,192 edges | flagged within 16,384 edges |
|---|---|---|---|---|---|---|
| isgad-dB x leads-cluster vs leads x leads-cluster | 0/12/0 | 0/9/3 | 3/7/2 | +1 (0/9/3) | -0.0004 (1/9/2) | +0.0038 (4/6/2) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | 0/12/0 | 0/9/3 | 2/9/1 | +1 (0/9/3) | +0.0000 (1/9/2) | +0.0033 (4/6/2) |
| isgad-dBplus x leads-cluster vs leads x leads-cluster | 0/12/0 | 0/0/12 | 3/2/7 | +29 (0/2/10) | -0.1242 (3/3/6) | -0.1221 (3/2/7) |
| isgad-dBplus x leads-cluster vs leads-eqref x leads-cluster | 0/12/0 | 0/0/12 | 4/1/7 | +29 (0/2/10) | -0.1238 (4/3/5) | -0.1225 (4/1/7) |
| isgad-dB x knn-k1 vs leads x leads-cluster | 0/12/0 | 0/9/3 | 3/5/4 | +9 (0/9/3) | -0.0017 (0/9/3) | +0.0021 (4/5/3) |
| isgad-dB x knn-k1 vs leads-eqref x leads-cluster | 0/12/0 | 0/9/3 | 4/5/3 | +9 (0/9/3) | -0.0013 (0/10/2) | +0.0017 (4/5/3) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | 0/12/0 | 0/4/8 | 5/3/4 | +13 (0/4/8) | -0.1237 (3/4/5) | -0.1175 (5/1/6) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | 0/12/0 | 0/4/8 | 5/3/4 | +13 (0/4/8) | -0.1233 (4/4/4) | -0.1179 (4/2/6) |
| leads x lof-k5 vs leads x leads-cluster | 0/9/3 | 0/12/0 | 4/3/5 | +0 (0/12/0) | -0.0021 (0/8/4) | +0.0008 (3/6/3) |
| leads x lof-k5 vs leads-eqref x leads-cluster | 0/9/3 | 0/12/0 | 4/4/4 | +0 (0/12/0) | -0.0017 (0/9/3) | +0.0004 (3/6/3) |
| leads x knn-k1 vs leads x leads-cluster | 0/12/0 | 0/12/0 | 3/4/5 | +0 (0/12/0) | -0.0021 (0/8/4) | -0.0021 (4/3/5) |
| leads x knn-k1 vs leads-eqref x leads-cluster | 0/12/0 | 0/12/0 | 1/6/5 | +0 (0/12/0) | -0.0017 (0/9/3) | -0.0025 (2/5/5) |

## (f) The window of the 'before the first complete attack' metrics (seed 23)

AUC (pre-compl.) and FPR (pre-compl.) are means over the snapshots taken before the first attack graph is complete. In every setting that is inside the first group of P = 50 test graphs, so these two metrics rest on 50 graphs per setting:

| setting | graphs | benign | attacks | drive-by | Java |
|---|---|---|---|---|---|
| ALL_tau25 | 50 | 38 | 12 | 4 | 8 |
| ALL_tau50 | 50 | 28 | 22 | 8 | 14 |
| ALL_tau75 | 50 | 25 | 25 | 9 | 16 |
| GFC_tau25 | 50 | 24 | 26 | 13 | 13 |
| GFC_tau50 | 50 | 24 | 26 | 12 | 14 |
| GFC_tau75 | 50 | 8 | 42 | 21 | 21 |
| YDC_tau25 | 50 | 24 | 26 | 13 | 13 |
| YDC_tau50 | 50 | 24 | 26 | 12 | 14 |
| YDC_tau75 | 50 | 8 | 42 | 21 | 21 |
| YDG_tau25 | 50 | 24 | 26 | 13 | 13 |
| YDG_tau50 | 50 | 24 | 26 | 12 | 14 |
| YDG_tau75 | 50 | 8 | 42 | 21 | 21 |

Same attack graphs in the first group of GFC, YDC and YDG at the same tau: tau25: True, tau50: True, tau75: True.

## Seed spread (seeds 23-27; vectors fixed, the seed sets the stream layout, the k-medoids initialisation and the folds)

The vectors, the graphs and the test labels are the same at every seed: these runs measure the sensitivity to the stream layout, the clustering and the folds, not out-of-sample performance. Mean over the 12 settings for each seed, then mean ± sample sd (ddof = 1) over the 5 seeds. LEADS reference: LEADS's own runs of seeds 23-27, where the seed also re-draws LEADS's 25 prototypes.

| cell | AUC (stream) | mean prefix AUC (q >= 1,024) | AUC (pre-compl.) | FPR (pre-compl.) | FPR (growing benign) | benign ever alarmed | attacks detected | median delay, misses = never | AUC@9.7k |
|---|---|---|---|---|---|---|---|---|---|
| LEADS (M=25) x LEADS stage-wise, per-cluster thr. | 0.969 ± 0.001 | 0.704 ± 0.002 | 0.781 ± 0.011 | 0.011 ± 0.006 | 0.016 ± 0.000 | 0.204 ± 0.005 | 1.000 ± 0.000 | 6,333 ± 397 | 0.739 ± 0.006 |
| ISGAD d_B (m=10) x LEADS stage-wise, per-cluster thr. | 0.946 ± 0.005 | 0.695 ± 0.001 | 0.771 ± 0.009 | 0.019 ± 0.004 | 0.026 ± 0.000 | 0.261 ± 0.006 | 0.995 ± 0.000 | 6,217 ± 443 | 0.762 ± 0.001 |
| ISGAD d_B+ (m=10) x ISGAD kNN k=1, OOF thr. | 0.962 ± 0.002 | 0.671 ± 0.000 | 0.767 ± 0.013 | 0.013 ± 0.004 | 0.019 ± 0.001 | 0.163 ± 0.005 | 0.947 ± 0.010 | 7,366 ± 144 | 0.789 ± 0.000 |
| LEADS (M=25) x ISGAD LOF k=5, OOF thr. | 0.976 ± 0.002 | 0.709 ± 0.000 | 0.787 ± 0.010 | 0.010 ± 0.004 | 0.013 ± 0.001 | 0.148 ± 0.003 | 1.000 ± 0.000 | 6,888 ± 141 | 0.787 ± 0.000 |
| LEADS (M=25) x ISGAD kNN k=1, OOF thr. | 0.966 ± 0.001 | 0.714 ± 0.000 | 0.796 ± 0.011 | 0.008 ± 0.004 | 0.013 ± 0.001 | 0.121 ± 0.003 | 1.000 ± 0.000 | 6,987 ± 236 | 0.775 ± 0.000 |
| LEADS (M=25), ISGAD's reference set x LEADS stage-wise, per-cluster thr. | 0.963 ± 0.001 | 0.707 ± 0.001 | 0.782 ± 0.010 | 0.012 ± 0.005 | 0.026 ± 0.000 | 0.232 ± 0.003 | 1.000 ± 0.000 | 6,389 ± 389 | 0.743 ± 0.004 |
| LEADS (M=25), ISGAD's reference set x ISGAD LOF k=5, OOF thr. | 0.966 ± 0.010 | 0.709 ± 0.000 | 0.788 ± 0.010 | 0.010 ± 0.004 | 0.021 ± 0.001 | 0.184 ± 0.007 | 1.000 ± 0.000 | 6,887 ± 248 | 0.784 ± 0.000 |
| LEADS (M=25), ISGAD's reference set x ISGAD kNN k=1, OOF thr. | 0.945 ± 0.003 | 0.714 ± 0.000 | 0.795 ± 0.011 | 0.008 ± 0.004 | 0.025 ± 0.002 | 0.154 ± 0.008 | 0.997 ± 0.005 | 6,987 ± 236 | 0.777 ± 0.000 |
| LEADS stage-wise, per-cluster thr. (LEADS's own run) | 0.968 ± 0.001 | 0.704 ± 0.002 | 0.781 ± 0.011 | 0.012 ± 0.006 | 0.017 ± 0.001 | 0.206 ± 0.007 | 1.000 ± 0.000 | 6,230 ± 289 | 0.739 ± 0.006 |

Paired per seed (12 settings), B = cell, A = the LEADS cell named; mean diff (W/T/L for B):

| comparison | seed | AUC (stream) | AUC (pre-compl.) | FPR (pre-compl.) | benign ever alarmed | attacks detected |
|---|---|---|---|---|---|---|
| isgad-dB x leads-cluster vs leads x leads-cluster | 23 | -0.0247 (2/0/10) | -0.0111 (4/0/8) | +0.0173 (1/1/10) | +0.0496 (1/0/11) | -0.0050 (0/9/3) |
| isgad-dB x leads-cluster vs leads x leads-cluster | 24 | -0.0153 (4/0/8) | -0.0198 (3/0/9) | +0.0057 (2/2/8) | +0.0589 (1/0/11) | -0.0050 (0/9/3) |
| isgad-dB x leads-cluster vs leads x leads-cluster | 25 | -0.0239 (3/0/9) | -0.0091 (5/0/7) | +0.0035 (3/1/8) | +0.0644 (1/0/11) | -0.0050 (0/9/3) |
| isgad-dB x leads-cluster vs leads x leads-cluster | 26 | -0.0252 (3/0/9) | -0.0009 (8/0/4) | +0.0033 (6/0/6) | +0.0510 (1/1/10) | -0.0050 (0/9/3) |
| isgad-dB x leads-cluster vs leads x leads-cluster | 27 | -0.0253 (2/0/10) | -0.0099 (4/0/8) | +0.0069 (4/0/8) | +0.0582 (1/0/11) | -0.0050 (0/9/3) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | 23 | -0.0174 (5/0/7) | -0.0124 (3/0/9) | +0.0157 (1/1/10) | +0.0177 (2/0/10) | -0.0050 (0/9/3) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | 24 | -0.0071 (6/0/6) | -0.0197 (4/0/8) | +0.0048 (4/2/6) | +0.0287 (2/0/10) | -0.0050 (0/9/3) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | 25 | -0.0198 (4/0/8) | -0.0099 (5/0/7) | +0.0038 (3/1/8) | +0.0358 (2/1/9) | -0.0050 (0/9/3) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | 26 | -0.0210 (3/0/9) | -0.0088 (6/0/6) | +0.0039 (5/0/7) | +0.0329 (3/0/9) | -0.0050 (0/9/3) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | 27 | -0.0192 (4/0/8) | -0.0078 (5/0/7) | +0.0054 (3/0/9) | +0.0291 (2/0/10) | -0.0050 (0/9/3) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | 23 | -0.0085 (7/0/5) | -0.0127 (8/0/4) | +0.0095 (2/1/9) | -0.0429 (9/0/3) | -0.0633 (0/4/8) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | 24 | -0.0099 (7/0/5) | -0.0141 (9/0/3) | -0.0008 (6/1/5) | -0.0453 (9/0/3) | -0.0604 (0/4/8) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | 25 | -0.0041 (7/0/5) | -0.0095 (5/0/7) | +0.0065 (1/1/10) | -0.0321 (8/0/4) | -0.0400 (0/5/7) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | 26 | -0.0065 (7/0/5) | -0.0152 (9/0/3) | -0.0065 (10/1/1) | -0.0489 (9/0/3) | -0.0538 (0/4/8) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | 27 | -0.0079 (6/0/6) | -0.0186 (7/0/5) | +0.0008 (6/0/6) | -0.0344 (8/1/3) | -0.0458 (0/5/7) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | 23 | -0.0011 (7/0/5) | -0.0141 (8/0/4) | +0.0079 (2/1/9) | -0.0747 (8/1/3) | -0.0633 (0/4/8) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | 24 | -0.0017 (7/0/5) | -0.0140 (9/0/3) | -0.0017 (7/1/4) | -0.0755 (9/0/3) | -0.0604 (0/4/8) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | 25 | +0.0001 (7/0/5) | -0.0103 (5/0/7) | +0.0067 (2/1/9) | -0.0607 (9/0/3) | -0.0400 (0/5/7) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | 26 | -0.0023 (7/0/5) | -0.0230 (7/0/5) | -0.0059 (9/1/2) | -0.0671 (9/1/2) | -0.0538 (0/4/8) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | 27 | -0.0018 (7/0/5) | -0.0165 (6/0/6) | -0.0007 (6/1/5) | -0.0635 (9/0/3) | -0.0458 (0/5/7) |
| isgad-dBplus x knn-k1 vs leads x knn-k1 | 23 | -0.0043 (7/0/5) | -0.0262 (7/0/5) | +0.0076 (4/0/8) | +0.0415 (0/0/12) | -0.0633 (0/4/8) |
| isgad-dBplus x knn-k1 vs leads x knn-k1 | 24 | -0.0052 (6/0/6) | -0.0311 (7/0/5) | +0.0040 (4/2/6) | +0.0341 (2/1/9) | -0.0604 (0/4/8) |
| isgad-dBplus x knn-k1 vs leads x knn-k1 | 25 | -0.0010 (7/0/5) | -0.0223 (5/0/7) | +0.0110 (2/0/10) | +0.0468 (1/2/9) | -0.0400 (0/5/7) |
| isgad-dBplus x knn-k1 vs leads x knn-k1 | 26 | -0.0074 (6/0/6) | -0.0323 (8/0/4) | -0.0013 (6/2/4) | +0.0462 (2/0/10) | -0.0538 (0/4/8) |
| isgad-dBplus x knn-k1 vs leads x knn-k1 | 27 | -0.0044 (5/0/7) | -0.0340 (6/0/6) | +0.0044 (4/0/8) | +0.0433 (1/1/10) | -0.0458 (0/5/7) |
| isgad-dBplus x knn-k1 vs leads-eqref x knn-k1 | 23 | +0.0143 (8/0/4) | -0.0271 (7/0/5) | +0.0078 (4/0/8) | +0.0170 (3/1/8) | -0.0625 (0/4/8) |
| isgad-dBplus x knn-k1 vs leads-eqref x knn-k1 | 24 | +0.0169 (7/0/5) | -0.0308 (6/0/6) | +0.0036 (3/2/7) | -0.0009 (6/0/6) | -0.0596 (0/4/8) |
| isgad-dBplus x knn-k1 vs leads-eqref x knn-k1 | 25 | +0.0174 (7/0/5) | -0.0211 (5/0/7) | +0.0123 (2/0/10) | +0.0255 (4/0/8) | -0.0400 (0/5/7) |
| isgad-dBplus x knn-k1 vs leads-eqref x knn-k1 | 26 | +0.0136 (8/0/4) | -0.0314 (8/0/4) | -0.0021 (7/1/4) | +0.0010 (5/1/6) | -0.0538 (0/4/8) |
| isgad-dBplus x knn-k1 vs leads-eqref x knn-k1 | 27 | +0.0220 (7/0/5) | -0.0332 (6/0/6) | +0.0032 (5/0/7) | +0.0043 (3/2/7) | -0.0342 (0/5/7) |
| leads x lof-k5 vs leads x leads-cluster | 23 | +0.0066 (10/0/2) | +0.0042 (6/0/6) | +0.0003 (3/5/4) | -0.0530 (8/2/2) | +0.0000 (0/12/0) |
| leads x lof-k5 vs leads x leads-cluster | 24 | +0.0065 (11/0/1) | +0.0088 (10/0/2) | +0.0003 (6/2/4) | -0.0520 (11/0/1) | +0.0000 (0/12/0) |
| leads x lof-k5 vs leads x leads-cluster | 25 | +0.0087 (10/0/2) | +0.0067 (8/0/4) | -0.0039 (7/1/4) | -0.0557 (10/0/2) | +0.0000 (0/12/0) |
| leads x lof-k5 vs leads x leads-cluster | 26 | +0.0118 (12/0/0) | +0.0129 (9/0/3) | -0.0032 (7/1/4) | -0.0691 (10/1/1) | +0.0000 (0/12/0) |
| leads x lof-k5 vs leads x leads-cluster | 27 | +0.0031 (11/0/1) | +0.0002 (5/0/7) | -0.0011 (6/2/4) | -0.0499 (10/0/2) | +0.0000 (0/12/0) |
| leads x knn-k1 vs leads x leads-cluster | 23 | -0.0042 (9/0/3) | +0.0135 (10/0/2) | +0.0018 (4/2/6) | -0.0844 (11/1/0) | +0.0000 (0/12/0) |
| leads x knn-k1 vs leads x leads-cluster | 24 | -0.0047 (11/0/1) | +0.0170 (11/0/1) | -0.0048 (8/2/2) | -0.0794 (11/1/0) | +0.0000 (0/12/0) |
| leads x knn-k1 vs leads x leads-cluster | 25 | -0.0030 (10/0/2) | +0.0128 (10/0/2) | -0.0046 (8/2/2) | -0.0789 (11/1/0) | +0.0000 (0/12/0) |
| leads x knn-k1 vs leads x leads-cluster | 26 | +0.0009 (11/0/1) | +0.0171 (9/0/3) | -0.0052 (9/1/2) | -0.0951 (12/0/0) | +0.0000 (0/12/0) |
| leads x knn-k1 vs leads x leads-cluster | 27 | -0.0034 (9/0/3) | +0.0154 (9/0/3) | -0.0036 (6/4/2) | -0.0777 (10/1/1) | +0.0000 (0/12/0) |
| leads-eqref x lof-k5 vs leads-eqref x leads-cluster | 23 | +0.0017 (10/0/2) | +0.0032 (5/0/7) | -0.0000 (5/4/3) | -0.0501 (8/1/3) | -0.0004 (0/11/1) |
| leads-eqref x lof-k5 vs leads-eqref x leads-cluster | 24 | +0.0108 (11/0/1) | +0.0082 (9/0/3) | -0.0015 (5/2/5) | -0.0521 (11/0/1) | -0.0004 (0/11/1) |
| leads-eqref x lof-k5 vs leads-eqref x leads-cluster | 25 | +0.0071 (11/0/1) | +0.0075 (8/0/4) | -0.0028 (6/0/6) | -0.0498 (8/1/3) | +0.0000 (0/12/0) |
| leads-eqref x lof-k5 vs leads-eqref x leads-cluster | 26 | +0.0093 (11/0/1) | +0.0061 (8/0/4) | -0.0028 (6/1/5) | -0.0544 (8/0/4) | +0.0000 (0/12/0) |
| leads-eqref x lof-k5 vs leads-eqref x leads-cluster | 27 | -0.0147 (11/0/1) | +0.0032 (7/0/5) | -0.0008 (6/0/6) | -0.0310 (8/1/3) | +0.0000 (0/12/0) |
| leads-eqref x knn-k1 vs leads-eqref x leads-cluster | 23 | -0.0154 (8/0/4) | +0.0130 (9/0/3) | +0.0001 (6/2/4) | -0.0917 (12/0/0) | -0.0008 (0/11/1) |
| leads-eqref x knn-k1 vs leads-eqref x leads-cluster | 24 | -0.0185 (7/0/5) | +0.0167 (11/0/1) | -0.0052 (7/3/2) | -0.0746 (11/0/1) | -0.0008 (0/11/1) |
| leads-eqref x knn-k1 vs leads-eqref x leads-cluster | 25 | -0.0174 (6/0/6) | +0.0108 (9/0/3) | -0.0056 (8/2/2) | -0.0862 (12/0/0) | +0.0000 (0/12/0) |
| leads-eqref x knn-k1 vs leads-eqref x leads-cluster | 26 | -0.0159 (5/0/7) | +0.0084 (8/0/4) | -0.0039 (6/1/5) | -0.0680 (10/0/2) | +0.0000 (0/12/0) |
| leads-eqref x knn-k1 vs leads-eqref x leads-cluster | 27 | -0.0238 (6/0/6) | +0.0168 (9/0/3) | -0.0039 (7/2/3) | -0.0679 (11/0/1) | -0.0117 (0/11/1) |

Seed-averaged: per setting the mean over the 5 seeds, then paired over the 12 settings (B minus A, W/T/L for B, p (n non-zero)):

| comparison | metric | A | B | mean B - A | W/T/L (B) | p (n non-zero) |
|---|---|---|---|---|---|---|
| isgad-dB x leads-cluster vs leads x leads-cluster | AUC (stream) | 0.969 | 0.946 | -0.0229 | 3/0/9 | 0.007 (12) |
| isgad-dB x leads-cluster vs leads x leads-cluster | AUC (pre-compl.) | 0.781 | 0.771 | -0.0102 | 6/0/6 | 0.470 (12) |
| isgad-dB x leads-cluster vs leads x leads-cluster | FPR (pre-compl.) | 0.011 | 0.019 | +0.0073 | 2/0/10 | 0.003 (12) |
| isgad-dB x leads-cluster vs leads x leads-cluster | benign ever alarmed | 0.204 | 0.261 | +0.0564 | 0/1/11 | 0.001 (11) |
| isgad-dB x leads-cluster vs leads x leads-cluster | attacks detected | 1.000 | 0.995 | -0.0050 | 0/9/3 | 0.250 (3) |
| isgad-dB x leads-cluster vs leads x leads-cluster | mean prefix AUC (q >= 1,024) | 0.704 | 0.695 | -0.0086 | 6/0/6 | 0.569 (12) |
| isgad-dB x leads-cluster vs leads x leads-cluster | FPR (growing benign) | 0.016 | 0.026 | +0.0094 | 1/0/11 | 0.012 (12) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | AUC (stream) | 0.963 | 0.946 | -0.0169 | 5/0/7 | 0.176 (12) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | AUC (pre-compl.) | 0.782 | 0.771 | -0.0117 | 5/0/7 | 0.301 (12) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | FPR (pre-compl.) | 0.012 | 0.019 | +0.0067 | 3/0/9 | 0.021 (12) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | benign ever alarmed | 0.232 | 0.261 | +0.0288 | 2/0/10 | 0.147 (12) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | attacks detected | 1.000 | 0.995 | -0.0050 | 0/9/3 | 0.250 (3) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | mean prefix AUC (q >= 1,024) | 0.707 | 0.695 | -0.0112 | 5/0/7 | 0.233 (12) |
| isgad-dB x leads-cluster vs leads-eqref x leads-cluster | FPR (growing benign) | 0.026 | 0.026 | -0.0008 | 4/0/8 | 0.677 (12) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | AUC (stream) | 0.969 | 0.962 | -0.0074 | 7/0/5 | 0.470 (12) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | AUC (pre-compl.) | 0.781 | 0.767 | -0.0140 | 7/0/5 | 0.850 (12) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | FPR (pre-compl.) | 0.011 | 0.013 | +0.0019 | 5/0/7 | 0.424 (12) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | benign ever alarmed | 0.204 | 0.163 | -0.0407 | 9/0/3 | 0.016 (12) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | attacks detected | 1.000 | 0.947 | -0.0527 | 0/4/8 | 0.008 (8) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | mean prefix AUC (q >= 1,024) | 0.704 | 0.671 | -0.0332 | 8/0/4 | 0.733 (12) |
| isgad-dBplus x knn-k1 vs leads x leads-cluster | FPR (growing benign) | 0.016 | 0.019 | +0.0029 | 5/0/7 | 0.470 (12) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | AUC (stream) | 0.963 | 0.962 | -0.0014 | 7/0/5 | 0.791 (12) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | AUC (pre-compl.) | 0.782 | 0.767 | -0.0156 | 7/0/5 | 0.970 (12) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | FPR (pre-compl.) | 0.012 | 0.013 | +0.0013 | 3/0/9 | 0.519 (12) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | benign ever alarmed | 0.232 | 0.163 | -0.0683 | 9/0/3 | 0.012 (12) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | attacks detected | 1.000 | 0.947 | -0.0527 | 0/4/8 | 0.008 (8) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | mean prefix AUC (q >= 1,024) | 0.707 | 0.671 | -0.0358 | 8/0/4 | 0.733 (12) |
| isgad-dBplus x knn-k1 vs leads-eqref x leads-cluster | FPR (growing benign) | 0.026 | 0.019 | -0.0073 | 8/0/4 | 0.110 (12) |
| isgad-dBplus x knn-k1 vs leads x knn-k1 | AUC (stream) | 0.966 | 0.962 | -0.0045 | 7/0/5 | 0.910 (12) |
| isgad-dBplus x knn-k1 vs leads x knn-k1 | AUC (pre-compl.) | 0.796 | 0.767 | -0.0292 | 7/0/5 | 0.970 (12) |
| isgad-dBplus x knn-k1 vs leads x knn-k1 | FPR (pre-compl.) | 0.008 | 0.013 | +0.0051 | 3/0/9 | 0.092 (12) |
| isgad-dBplus x knn-k1 vs leads x knn-k1 | benign ever alarmed | 0.121 | 0.163 | +0.0424 | 1/1/10 | 0.002 (11) |
| isgad-dBplus x knn-k1 vs leads x knn-k1 | attacks detected | 1.000 | 0.947 | -0.0527 | 0/4/8 | 0.008 (8) |
| isgad-dBplus x knn-k1 vs leads x knn-k1 | mean prefix AUC (q >= 1,024) | 0.714 | 0.671 | -0.0430 | 8/0/4 | 0.733 (12) |
| isgad-dBplus x knn-k1 vs leads x knn-k1 | FPR (growing benign) | 0.013 | 0.019 | +0.0066 | 3/0/9 | 0.007 (12) |
| isgad-dBplus x knn-k1 vs leads-eqref x knn-k1 | AUC (stream) | 0.945 | 0.962 | +0.0168 | 8/0/4 | 0.677 (12) |
| isgad-dBplus x knn-k1 vs leads-eqref x knn-k1 | AUC (pre-compl.) | 0.795 | 0.767 | -0.0287 | 7/0/5 | 0.970 (12) |
| isgad-dBplus x knn-k1 vs leads-eqref x knn-k1 | FPR (pre-compl.) | 0.008 | 0.013 | +0.0050 | 3/0/9 | 0.092 (12) |
| isgad-dBplus x knn-k1 vs leads-eqref x knn-k1 | benign ever alarmed | 0.154 | 0.163 | +0.0094 | 5/0/7 | 0.519 (12) |
| isgad-dBplus x knn-k1 vs leads-eqref x knn-k1 | attacks detected | 0.997 | 0.947 | -0.0500 | 0/4/8 | 0.008 (8) |
| isgad-dBplus x knn-k1 vs leads-eqref x knn-k1 | mean prefix AUC (q >= 1,024) | 0.714 | 0.671 | -0.0428 | 9/0/3 | 0.677 (12) |
| isgad-dBplus x knn-k1 vs leads-eqref x knn-k1 | FPR (growing benign) | 0.025 | 0.019 | -0.0062 | 6/0/6 | 0.910 (12) |
| leads x lof-k5 vs leads x leads-cluster | AUC (stream) | 0.969 | 0.976 | +0.0073 | 11/0/1 | 0.034 (12) |
| leads x lof-k5 vs leads x leads-cluster | AUC (pre-compl.) | 0.781 | 0.787 | +0.0065 | 8/0/4 | 0.266 (12) |
| leads x lof-k5 vs leads x leads-cluster | FPR (pre-compl.) | 0.011 | 0.010 | -0.0015 | 7/0/5 | 0.301 (12) |
| leads x lof-k5 vs leads x leads-cluster | benign ever alarmed | 0.204 | 0.148 | -0.0560 | 11/0/1 | 0.009 (12) |
| leads x lof-k5 vs leads x leads-cluster | attacks detected | 1.000 | 1.000 | +0.0000 | 0/12/0 | - |
| leads x lof-k5 vs leads x leads-cluster | mean prefix AUC (q >= 1,024) | 0.704 | 0.709 | +0.0046 | 8/0/4 | 0.339 (12) |
| leads x lof-k5 vs leads x leads-cluster | FPR (growing benign) | 0.016 | 0.013 | -0.0036 | 8/0/4 | 0.176 (12) |
| leads x knn-k1 vs leads x leads-cluster | AUC (stream) | 0.969 | 0.966 | -0.0029 | 9/0/3 | 0.064 (12) |
| leads x knn-k1 vs leads x leads-cluster | AUC (pre-compl.) | 0.781 | 0.796 | +0.0152 | 11/0/1 | 0.001 (12) |
| leads x knn-k1 vs leads x leads-cluster | FPR (pre-compl.) | 0.011 | 0.008 | -0.0032 | 10/0/2 | 0.034 (12) |
| leads x knn-k1 vs leads x leads-cluster | benign ever alarmed | 0.204 | 0.121 | -0.0831 | 12/0/0 | 0.000 (12) |
| leads x knn-k1 vs leads x leads-cluster | attacks detected | 1.000 | 1.000 | +0.0000 | 0/12/0 | - |
| leads x knn-k1 vs leads x leads-cluster | mean prefix AUC (q >= 1,024) | 0.704 | 0.714 | +0.0098 | 12/0/0 | 0.000 (12) |
| leads x knn-k1 vs leads x leads-cluster | FPR (growing benign) | 0.016 | 0.013 | -0.0037 | 8/0/4 | 0.129 (12) |
| leads-eqref x lof-k5 vs leads-eqref x leads-cluster | AUC (stream) | 0.963 | 0.966 | +0.0028 | 11/0/1 | 0.034 (12) |
| leads-eqref x lof-k5 vs leads-eqref x leads-cluster | AUC (pre-compl.) | 0.782 | 0.788 | +0.0056 | 8/0/4 | 0.339 (12) |
| leads-eqref x lof-k5 vs leads-eqref x leads-cluster | FPR (pre-compl.) | 0.012 | 0.010 | -0.0016 | 5/0/7 | 0.424 (12) |
| leads-eqref x lof-k5 vs leads-eqref x leads-cluster | benign ever alarmed | 0.232 | 0.184 | -0.0475 | 9/0/3 | 0.034 (12) |
| leads-eqref x lof-k5 vs leads-eqref x leads-cluster | attacks detected | 1.000 | 1.000 | -0.0002 | 0/11/1 | 1.000 (1) |
| leads-eqref x lof-k5 vs leads-eqref x leads-cluster | mean prefix AUC (q >= 1,024) | 0.707 | 0.709 | +0.0021 | 7/0/5 | 0.569 (12) |
| leads-eqref x lof-k5 vs leads-eqref x leads-cluster | FPR (growing benign) | 0.026 | 0.021 | -0.0053 | 7/0/5 | 0.424 (12) |
| leads-eqref x knn-k1 vs leads-eqref x leads-cluster | AUC (stream) | 0.963 | 0.945 | -0.0182 | 8/0/4 | 0.791 (12) |
| leads-eqref x knn-k1 vs leads-eqref x leads-cluster | AUC (pre-compl.) | 0.782 | 0.795 | +0.0131 | 11/0/1 | 0.005 (12) |
| leads-eqref x knn-k1 vs leads-eqref x leads-cluster | FPR (pre-compl.) | 0.012 | 0.008 | -0.0037 | 10/0/2 | 0.052 (12) |
| leads-eqref x knn-k1 vs leads-eqref x leads-cluster | benign ever alarmed | 0.232 | 0.154 | -0.0777 | 12/0/0 | 0.000 (12) |
| leads-eqref x knn-k1 vs leads-eqref x leads-cluster | attacks detected | 1.000 | 0.997 | -0.0027 | 0/10/2 | 0.500 (2) |
| leads-eqref x knn-k1 vs leads-eqref x leads-cluster | mean prefix AUC (q >= 1,024) | 0.707 | 0.714 | +0.0070 | 10/0/2 | 0.016 (12) |
| leads-eqref x knn-k1 vs leads-eqref x leads-cluster | FPR (growing benign) | 0.026 | 0.025 | -0.0011 | 7/0/5 | 0.733 (12) |

## Ties: AUC / AP on ranking scores rounded to 9 significant digits

Every run (756: every harness run of the seed-23 grid, the controls and the seed runs, and LEADS's own 36 seed-23 reference runs) was re-evaluated with LEADS's `evaluate_run`, unchanged except that every AP / AUC (snapshots of the stream, prefix stages, static) is computed on the ranking scores rounded to 9 significant digits (`float(f"{x:.9g}")`, infinities kept). The mean prefix AUC (a metric derived here) is reported on the rounded scores; every metric of LEADS is reported as LEADS computes it, and the list below gives what the rounding would change.

- runs where a reported number changes at all: 149 of 756; by metric: ap_stream 2 runs (largest change 9.9e-08), auc_prefix_mean 149 runs (largest change 0.0005), auc_stream 2 runs (largest change 2e-07)
- at the 3 decimals shown: 18 runs (auc_prefix_mean); non-ranking fields changed: 0
- runs with a change, by representation: concat 14, concat-leadsblock 14, leads 40, leads-eqref 44, leads-randref 15, ref:original 10, ref:stagewise 6, ref:stagewise_oof 6. Rankings of the d_B / d_B+ cells change in no run.
- per-stage prefix values changed (first 30 differences of each run) at stages q = 5793, 6889, 8192, 11585, 13777; the four reported prefix stages are 4871 / 9742 / 13777 / 19484. On LEADS's embedding, graphs whose vectors differ only by float noise (checked on leads x leads-cluster ALL_tau75, stage 6889: vectors within 1.7e-16, ratio scores 0.15778959156905 vs 0.15778959156902) are ordered by the raw ranking.

| ranking | rankings with both classes | with an attack/benign tie (raw) | with an attack/benign tie (rounded) | where rounding created a new tie |
|---|---|---|---|---|
| prefix | 40,824 | 36,576 | 36,580 | 231 |
| static | 744 | 0 | 0 | 0 |
| stream | 2,818,935 | 251,913 | 251,914 | 12 |

Runs whose LEADS metrics change (raw -> rounded):

- leads-eqref_leads-cluster_YDC_tau25_seed25: auc_stream 0.9603928765076655 -> 0.9603926769491554; ap_stream 0.9495865018203501 -> 0.9495864025650878
- leads-eqref_leads-cluster_YDG_tau25_seed24: auc_stream 0.9472399848250016 -> 0.9472399607426591; ap_stream 0.936311121587733 -> 0.9363111094525738

## CPU cost

States: CPU seconds to compute every state of every graph of the setting (training and test graphs, all stages) from the vector meta: LEADS = `leads-core prefixes --complete` (M = 25); ISGAD = process CPU time of `StreamGED.add_edges` summed over graphs (m = 10 prototypes, one model each for d_B and d_B+), prototype selection apart. Detection: `leads-core detect` stream time of LEADS's own runs (test edges only, single thread). Harness run: process CPU of one harness evaluation (stage models / ISGAD detector fit, stream replay, evaluation; it does not embed any edge). Shared machine (load 6-17).

| setting | edges (all graphs) | LEADS states CPU s | d_B CPU s | d_B+ CPU s | LEADS edges/CPU s | d_B edges/CPU s | d_B+ edges/CPU s | d_B / LEADS CPU | LEADS detect stream s (orig. / stage-wise / OOF) |
|---|---|---|---|---|---|---|---|---|---|
| ALL_tau25 | 92,555,343 | 39.3 | 2,955 | 2,218 | 2.36 M | 31.3 k | 41.7 k | 75x | 31.1 / 26.6 / 25.0 |
| ALL_tau50 | 92,555,343 | 39.9 | 3,037 | 2,284 | 2.32 M | 30.5 k | 40.5 k | 76x | 20.9 / 18.0 / 17.5 |
| ALL_tau75 | 92,555,343 | 39.3 | 3,320 | 2,564 | 2.36 M | 27.9 k | 36.1 k | 84x | 10.9 / 9.6 / 10.2 |
| GFC_tau25 | 50,151,063 | 23.7 | 1,784 | 1,340 | 2.11 M | 28.1 k | 37.4 k | 75x | 14.9 / 13.8 / 14.2 |
| GFC_tau50 | 50,151,063 | 23.3 | 1,783 | 1,381 | 2.15 M | 28.1 k | 36.3 k | 76x | 12.0 / 10.1 / 12.6 |
| GFC_tau75 | 50,151,063 | 23.3 | 2,107 | 1,627 | 2.15 M | 23.8 k | 30.8 k | 91x | 6.9 / 8.3 / 6.2 |
| YDC_tau25 | 77,521,380 | 34.3 | 2,783 | 2,010 | 2.26 M | 27.9 k | 38.6 k | 81x | 25.2 / 34.6 / 28.1 |
| YDC_tau50 | 77,521,380 | 34.6 | 2,825 | 2,107 | 2.24 M | 27.4 k | 36.8 k | 82x | 20.1 / 19.6 / 20.6 |
| YDC_tau75 | 77,521,380 | 34.1 | 3,220 | 2,392 | 2.27 M | 24.1 k | 32.4 k | 94x | 12.1 / 11.3 / 12.1 |
| YDG_tau25 | 51,769,276 | 24.5 | 1,503 | 1,166 | 2.11 M | 34.4 k | 44.4 k | 61x | 21.8 / 19.3 / 21.0 |
| YDG_tau50 | 51,769,276 | 25.0 | 1,517 | 1,189 | 2.07 M | 34.1 k | 43.6 k | 61x | 16.4 / 14.9 / 15.8 |
| YDG_tau75 | 51,769,276 | 24.9 | 1,781 | 1,399 | 2.08 M | 29.1 k | 37.0 k | 72x | 10.4 / 9.3 / 8.5 |

Total over the 12 settings: LEADS states 366 CPU s, d_B 28,617 CPU s, d_B+ 21,677 CPU s (815,991,186 edges per representation). ISGAD's prototype selection (d_B between complete training graphs, POT) adds 677 CPU s once for all settings.

Harness run (detector fit + stream replay + LEADS evaluation), process CPU s per setting:

| representation | detector | mean | min | max |
|---|---|---|---|---|
| LEADS (M=25) | LEADS stage-wise, per-cluster thr. | 41.0 | 28.1 | 73.6 |
| LEADS (M=25) | LEADS stage-wise, OOF thr. | 165.3 | 103.8 | 274.0 |
| LEADS (M=25) | ISGAD LOF k=5, OOF thr. | 13.1 | 6.7 | 25.2 |
| LEADS (M=25) | ISGAD kNN k=1, OOF thr. | 11.8 | 5.5 | 23.0 |
| ISGAD d_B (m=10) | LEADS stage-wise, per-cluster thr. | 39.2 | 26.3 | 66.1 |
| ISGAD d_B (m=10) | LEADS stage-wise, OOF thr. | 161.7 | 101.1 | 298.0 |
| ISGAD d_B (m=10) | ISGAD LOF k=5, OOF thr. | 12.7 | 6.6 | 24.0 |
| ISGAD d_B (m=10) | ISGAD kNN k=1, OOF thr. | 11.9 | 5.6 | 23.7 |
| ISGAD d_B+ (m=10) | LEADS stage-wise, per-cluster thr. | 37.3 | 26.6 | 62.7 |
| ISGAD d_B+ (m=10) | LEADS stage-wise, OOF thr. | 150.9 | 96.5 | 273.0 |
| ISGAD d_B+ (m=10) | ISGAD LOF k=5, OOF thr. | 12.8 | 6.6 | 23.9 |
| ISGAD d_B+ (m=10) | ISGAD kNN k=1, OOF thr. | 11.9 | 5.6 | 23.1 |
| LEADS (+) d_B | LEADS stage-wise, per-cluster thr. | 39.9 | 27.5 | 65.9 |
| LEADS (+) d_B | LEADS stage-wise, OOF thr. | 155.7 | 95.3 | 290.6 |
| LEADS (+) d_B | ISGAD LOF k=5, OOF thr. | 13.0 | 7.0 | 23.9 |
| LEADS (+) d_B | ISGAD kNN k=1, OOF thr. | 10.8 | 5.0 | 21.3 |
