# ISGAD against LEADS on LEADS's own StreamSpot protocol

Final reading of the head-to-head, after the verification round. Every number in this file is filled in by
`scripts/leads_protocol_run.py tables` from the run records (`head2head/runs/`) and the JSON files of the gate, the
cost benchmark and the mimicry study (template: `head2head/RESULTS.template.md`). All tables are in `HEAD2HEAD.md`,
all values in `head2head.json`. Seed 23 and means over the 12 settings unless stated; "W/T/L" counts the settings
won / tied / lost by the second cell of a comparison; p is an exact signed-rank test on the non-zero differences
(n of them), descriptive only, because the 12 settings share graphs.

## In short

- **As a representation, ISGAD does not beat LEADS on LEADS's protocol.** With LEADS's stage-wise detector and the
  same reference graphs on both sides, d_B has a lower stream AUC (0.944 against
  0.962 for LEADS, W/T/L for d_B 5/0/7), a
  higher false-positive rate before the first complete attack (1/1/10), a lower mean
  prefix AUC (3/0/9) and a lower AUC on complete graphs
  (0/0/12).
  d_B+ never flags 152 to 349 drive-by attack instances
  (sum over the 12 settings), which LEADS always flags.
- **Part of the gap reported before this round was not the representation.** The ISGAD cells left ISGAD's 10
  prototype graphs out of their reference sets, the LEADS cells did not. These graphs are the most spread-out benign
  training graphs (farthest-point selection); leaving them out of LEADS's own reference sets lowers LEADS's stream
  AUC from 0.969 to 0.962 and raises its benign alarms from 0.204
  to 0.236. Leaving 10 random training graphs out instead changes LEADS x per-cluster much less
  (0.969 / 0.216); under kNN and OOF thresholds it also lowers LEADS's stream AUC, so there part
  of the effect is the smaller reference set. All comparisons below are given both ways.
- **ISGAD is never earlier.** The "earlier first alarm" reported before came from LEADS's delay metric, a median
  over the detected attacks only: an ISGAD cell that misses drive-by attacks looks faster. Per attack family, no ISGAD
  cell flags Java or drive-by attacks earlier than LEADS in any setting.
- **The stage-wise detector, not the GED representation, is what carries over.** ISGAD's stage detectors (LOF k = 5
  or kNN k = 1 with out-of-fold quantile thresholds), run on LEADS's own vectors, flag fewer benign graphs than
  LEADS's per-cluster thresholds: 0.120 against 0.204 with kNN
  (11/1/0), still flagging every attack graph, and fewer benign alarms at every seed and with
  either reference set. These detectors are generic and they work at another operating point, so this is a detector
  result, not a result about d_B.
- **Against the published LEADS detector** (clusters of complete graphs, applied to growing graphs), every ISGAD cell
  is far better before completion: false-positive rate before the first complete attack
  1.000 against 0.022 (d_B) and benign graphs ever flagged 1.000
  against 0.254. That gain comes from conditioning on the stage, which LEADS's own (unpublished)
  stage-wise mode has as well, with better numbers than ISGAD.
- **Cost and mimicry.** ISGAD costs 107 x LEADS's CPU per edge (d_B, m = 10) and 21 x its memory per graph;
  on LEADS's stage grid, the incremental engine is not faster than recomputing d_B at the stages. Under mimicry and
  dilution both methods fail the same way; the monotonicity of d_B+ holds exactly but detects nothing.

## 1. Protocol

The 12 settings are LEADS's: StreamSpot (`data/streamspot-dataset-001.tsv` of the LEADS repository, 700 graphs,
attacks 300-399 drive-by download and 600-699 Java), the sub-datasets ALL / GFC / YDC / YDG and the training rates
tau = 25 / 50 / 75 % with the paper's split files, seed 23. The test graphs are streamed in groups of P = 50 with
their edges interleaved at random as `leads-core detect` does, a snapshot every 10,000 edges, and the stage grid
q_i = round(2^(i/4)) of `leads.stages`. Every cell is a run directory evaluated by LEADS's own code (split, k-medoids
models, stage models, both threshold rules, `evaluate_run`, the metrics of `leads summarize --stream`); only the
interleaving of `leads-core detect` is re-implemented (`isgad.leadsproto`), and the gate below shows it is
identical. A cell is a representation (a vector file with one row per stage state of every graph: LEADS's own
seed-23 vectors, ISGAD's d_B or d_B+ features with m = 10 prototype graphs, or their concatenation) times a detector
(LEADS's stage-wise k-medoids with per-cluster or out-of-fold thresholds, or ISGAD's LOF k = 5 / kNN k = 1 with
out-of-fold thresholds). The published LEADS detector (`original`) needs the state after every edge and comes from
LEADS's own runs. Three metrics are derived from the same run files: the mean prefix AUC over every stage
q >= 1,024 that all test graphs reach, and per-family misses and median delays that count never-flagged attacks.

## 2. Gate: exactness on LEADS's own vectors

- The harness fed with LEADS's own vectors reproduces LEADS's own stage-wise runs in all
  24 runs (12 settings x per-cluster and out-of-fold thresholds): 0 differing summary
  fields out of 21,360, 0 differing decisions out of
  36,651,200 (test graph x snapshot), 0 differing float32 scores. The
  complete-graph models differ only in the last bits (LEADS clusters a batch embedding, the vector files hold the
  streaming one): same clusters, centroids within 1.3e-13, thresholds within
  2.1e-13.
- In exact mode (`results/leads_protocol/gate/gate.json`, 4 runs) the run files are byte-identical to `leads run`'s.
- Parsing: ISGAD and LEADS read the same 700 graphs and 92,555,343 edges, with 0 count
  mismatches and identical per-graph arrays.
- Ties: every run (756: the whole grid, the controls, the seed runs and LEADS's own seed-23 runs) was
  re-evaluated with every AUC / AP computed on scores rounded to 9 significant digits. The mean prefix AUC is
  reported on the rounded scores; LEADS's own metrics are reported as LEADS computes them. Runs where the rounded and
  the raw ranking give a different reported number (for the mean prefix AUC, the raw value is the one not
  reported): 149 (ap_stream: 2 runs, largest change 9.9e-08; auc_prefix_mean: 149 runs, largest change 0.0005; auc_stream: 2 runs, largest change 2e-07); at 3 decimals: 18
  (auc_prefix_mean); non-ranking fields changed: 0. All of them use LEADS's embedding
  (representations: concat, concat-leadsblock, leads, leads-eqref, leads-randref, ref:original, ref:stagewise, ref:stagewise_oof): early states whose LEADS vectors differ only by float noise. Runs of d_B / d_B+
  cells with a change: 0.

## 3. Main head-to-head table

Mean ± sd over the 12 settings (seed 23). "LEADS, ISGAD's ref. set" = LEADS's vectors with ISGAD's 10 prototype
graphs left out of the reference sets, i.e. the same reference graphs as every ISGAD cell. Median delay counts a
never-flagged attack as infinitely late. `final AUC` = the deployed detector's scores at the end of the stream
(LEADS's Table 4 setting); static AUC = complete test graphs scored by each detector's own complete-graph model.

| cell (representation x detector) | AUC (stream) | mean prefix AUC | AUC (pre-compl.) | FPR (pre-compl.) | FPR (growing benign) | benign ever alarmed | attacks detected | median delay, misses = never | final AUC (end of stream) | static AUC (complete graphs) |
|---|---|---|---|---|---|---|---|---|---|---|
| LEADS x original (published) | 0.932 ± 0.026 | 0.577 ± 0.042 | 0.630 ± 0.020 | 1.000 ± 0.000 | 0.526 ± 0.096 | 1.000 ± 0.000 | 1.000 ± 0.000 | 1 ± 0 | 1.000 ± 0.001 | 1.000 ± 0.001 |
| LEADS x stage-wise per-cluster | 0.969 ± 0.010 | 0.705 ± 0.073 | 0.797 ± 0.051 | 0.005 ± 0.007 | 0.016 ± 0.006 | 0.204 ± 0.055 | 1.000 ± 0.000 | 6,674 ± 2,831 | 0.993 ± 0.004 | 1.000 ± 0.001 |
| LEADS x stage-wise OOF | 0.931 ± 0.076 | 0.706 ± 0.075 | 0.799 ± 0.053 | 0.009 ± 0.007 | 0.021 ± 0.008 | 0.218 ± 0.042 | 0.998 ± 0.002 | 6,362 ± 2,809 | 0.950 ± 0.089 | 1.000 ± 0.001 |
| LEADS, ISGAD's ref. set x stage-wise per-cluster | 0.962 ± 0.011 | 0.708 ± 0.072 | 0.799 ± 0.049 | 0.007 ± 0.007 | 0.027 ± 0.017 | 0.236 ± 0.091 | 1.000 ± 0.000 | 6,609 ± 2,621 | 0.984 ± 0.013 | 0.999 ± 0.002 |
| LEADS x ISGAD LOF k=5 | 0.976 ± 0.014 | 0.709 ± 0.083 | 0.801 ± 0.066 | 0.005 ± 0.006 | 0.014 ± 0.010 | 0.151 ± 0.056 | 1.000 ± 0.000 | 6,854 ± 2,644 | 0.992 ± 0.016 | 1.000 ± 0.000 |
| LEADS x ISGAD kNN k=1 | 0.965 ± 0.031 | 0.714 ± 0.084 | 0.811 ± 0.068 | 0.007 ± 0.007 | 0.012 ± 0.009 | 0.120 ± 0.036 | 1.000 ± 0.000 | 7,387 ± 3,233 | 0.986 ± 0.037 | 1.000 ± 0.001 |
| LEADS, ISGAD's ref. set x ISGAD LOF k=5 | 0.963 ± 0.046 | 0.709 ± 0.082 | 0.802 ± 0.065 | 0.007 ± 0.006 | 0.022 ± 0.015 | 0.186 ± 0.085 | 1.000 ± 0.001 | 6,630 ± 2,629 | 0.980 ± 0.047 | 1.000 ± 0.000 |
| LEADS, ISGAD's ref. set x ISGAD kNN k=1 | 0.946 ± 0.066 | 0.714 ± 0.083 | 0.812 ± 0.067 | 0.007 ± 0.006 | 0.023 ± 0.024 | 0.144 ± 0.053 | 0.999 ± 0.003 | 7,387 ± 3,233 | 0.967 ± 0.077 | 1.000 ± 0.001 |
| ISGAD d_B x stage-wise per-cluster | 0.944 ± 0.030 | 0.695 ± 0.052 | 0.786 ± 0.043 | 0.022 ± 0.017 | 0.025 ± 0.012 | 0.254 ± 0.059 | 0.995 ± 0.009 | 6,229 ± 2,276 | 0.965 ± 0.038 | 0.935 ± 0.050 |
| ISGAD d_B x stage-wise OOF | 0.932 ± 0.050 | 0.693 ± 0.055 | 0.777 ± 0.052 | 0.023 ± 0.020 | 0.028 ± 0.012 | 0.241 ± 0.068 | 0.922 ± 0.169 | 5,937 ± 2,270 | 0.950 ± 0.066 | 0.935 ± 0.050 |
| ISGAD d_B x ISGAD LOF k=5 | 0.813 ± 0.191 | 0.684 ± 0.040 | 0.779 ± 0.031 | 0.021 ± 0.015 | 0.027 ± 0.017 | 0.205 ± 0.062 | 0.953 ± 0.130 | 6,490 ± 2,559 | 0.817 ± 0.219 | 0.994 ± 0.015 |
| ISGAD d_B x ISGAD kNN k=1 | 0.937 ± 0.069 | 0.697 ± 0.052 | 0.784 ± 0.044 | 0.017 ± 0.011 | 0.020 ± 0.015 | 0.153 ± 0.052 | 0.955 ± 0.135 | 6,593 ± 2,941 | 0.956 ± 0.086 | 0.986 ± 0.018 |
| ISGAD d_B+ x stage-wise per-cluster | 0.914 ± 0.116 | 0.660 ± 0.006 | 0.766 ± 0.029 | 0.018 ± 0.011 | 0.028 ± 0.012 | 0.224 ± 0.081 | 0.855 ± 0.189 | 8,227 ± 2,285 | 0.939 ± 0.127 | 0.971 ± 0.029 |
| ISGAD d_B+ x stage-wise OOF | 0.949 ± 0.035 | 0.665 ± 0.005 | 0.776 ± 0.029 | 0.016 ± 0.012 | 0.025 ± 0.008 | 0.188 ± 0.030 | 0.921 ± 0.152 | 7,053 ± 1,664 | 0.977 ± 0.039 | 0.971 ± 0.029 |
| ISGAD d_B+ x ISGAD LOF k=5 | 0.901 ± 0.091 | 0.657 ± 0.004 | 0.763 ± 0.028 | 0.017 ± 0.016 | 0.030 ± 0.011 | 0.212 ± 0.067 | 0.900 ± 0.128 | 7,754 ± 1,753 | 0.914 ± 0.112 | 0.979 ± 0.031 |
| ISGAD d_B+ x ISGAD kNN k=1 | 0.960 ± 0.020 | 0.671 ± 0.007 | 0.785 ± 0.030 | 0.014 ± 0.011 | 0.019 ± 0.008 | 0.161 ± 0.037 | 0.937 ± 0.126 | 7,259 ± 1,626 | 0.984 ± 0.028 | 0.990 ± 0.016 |

## 4. Per setting (key cells)

Each cell lists LEADS x stage-wise per-cluster / the same with ISGAD's reference set / ISGAD d_B x stage-wise
per-cluster / ISGAD d_B+ x kNN k = 1 (the best ISGAD cell on the mean stream AUC).

| setting | AUC (stream) | benign ever alarmed | attacks detected | drive-by never flagged |
|---|---|---|---|---|
| ALL_tau25 | 0.981 / 0.980 / 0.912 / 0.946 | 0.227 / 0.240 / 0.259 / 0.128 | 1.000 / 1.000 / 1.000 / 0.625 | 0 / 0 / 0 / 75 |
| ALL_tau50 | 0.973 / 0.973 / 0.949 / 0.983 | 0.136 / 0.168 / 0.204 / 0.116 | 1.000 / 1.000 / 1.000 / 0.985 | 0 / 0 / 0 / 3 |
| ALL_tau75 | 0.957 / 0.954 / 0.964 / 0.970 | 0.144 / 0.112 / 0.192 / 0.128 | 1.000 / 1.000 / 1.000 / 0.995 | 0 / 0 / 0 / 1 |
| GFC_tau25 | 0.986 / 0.963 / 0.968 / 0.963 | 0.213 / 0.378 / 0.249 / 0.218 | 1.000 / 1.000 / 1.000 / 1.000 | 0 / 0 / 0 / 0 |
| GFC_tau50 | 0.979 / 0.978 / 0.859 / 0.966 | 0.147 / 0.187 / 0.213 / 0.200 | 1.000 / 1.000 / 1.000 / 1.000 | 0 / 0 / 0 / 0 |
| GFC_tau75 | 0.973 / 0.965 / 0.931 / 0.953 | 0.187 / 0.200 / 0.213 / 0.133 | 1.000 / 1.000 / 1.000 / 1.000 | 0 / 0 / 0 / 0 |
| YDC_tau25 | 0.971 / 0.959 / 0.955 / 0.902 | 0.324 / 0.427 / 0.329 / 0.178 | 1.000 / 1.000 / 0.980 / 0.690 | 0 / 0 / 4 / 62 |
| YDC_tau50 | 0.969 / 0.965 / 0.965 / 0.978 | 0.220 / 0.240 / 0.353 / 0.153 | 1.000 / 1.000 / 0.980 / 0.980 | 0 / 0 / 4 / 4 |
| YDC_tau75 | 0.959 / 0.955 / 0.955 / 0.968 | 0.227 / 0.187 / 0.200 / 0.187 | 1.000 / 1.000 / 0.980 / 0.985 | 0 / 0 / 4 / 3 |
| YDG_tau25 | 0.967 / 0.949 / 0.967 / 0.969 | 0.284 / 0.333 / 0.364 / 0.213 | 1.000 / 1.000 / 1.000 / 0.985 | 0 / 0 / 0 / 3 |
| YDG_tau50 | 0.959 / 0.944 / 0.952 / 0.972 | 0.180 / 0.200 / 0.227 / 0.107 | 1.000 / 1.000 / 1.000 / 0.995 | 0 / 0 / 0 / 1 |
| YDG_tau75 | 0.952 / 0.953 / 0.954 / 0.956 | 0.160 / 0.160 / 0.240 / 0.173 | 1.000 / 1.000 / 1.000 / 1.000 | 0 / 0 / 0 / 0 |

## 5. Same detector, as run and with equal reference sets

Reference-set controls: LEADS's vectors with ISGAD's 10 prototype graphs, or 10 random training graphs, left out of
every reference set. Value, then the difference to LEADS with all training graphs and its W/T/L:

| cell | AUC (stream) | benign ever alarmed | FPR (growing benign) | FPR (pre-compl.) | static AUC |
|---|---|---|---|---|---|
| LEADS, ISGAD's ref. set x stage-wise per-cluster | 0.962 (-0.0074, 1/0/11) | 0.236 (+0.0319, 2/1/9) | 0.027 (+0.0105, 1/0/11) | 0.007 (+0.0016, 0/8/4) | 0.999 (-0.0001, 1/9/2) |
| LEADS, ISGAD's ref. set x stage-wise OOF | 0.926 (-0.0055, 3/0/9) | 0.229 (+0.0107, 4/1/7) | 0.027 (+0.0060, 3/0/9) | 0.008 (-0.0015, 4/6/2) | 0.999 (-0.0001, 1/9/2) |
| LEADS, ISGAD's ref. set x ISGAD LOF k=5 | 0.963 (-0.0123, 2/0/10) | 0.186 (+0.0348, 2/4/6) | 0.022 (+0.0081, 2/1/9) | 0.007 (+0.0013, 0/8/4) | 1.000 (+0.0001, 2/7/3) |
| LEADS, ISGAD's ref. set x ISGAD kNN k=1 | 0.946 (-0.0185, 3/0/9) | 0.144 (+0.0246, 2/0/10) | 0.023 (+0.0113, 1/0/11) | 0.007 (-0.0002, 1/11/0) | 1.000 (+0.0002, 2/9/1) |
| LEADS, 10 random out x stage-wise per-cluster | 0.969 (+0.0001, 4/0/8) | 0.216 (+0.0115, 3/4/5) | 0.020 (+0.0037, 3/0/9) | 0.006 (+0.0008, 1/9/2) | 0.999 (-0.0003, 1/9/2) |
| LEADS, 10 random out x stage-wise OOF | 0.920 (-0.0110, 4/0/8) | 0.249 (+0.0313, 6/1/5) | 0.021 (+0.0006, 6/0/6) | 0.008 (-0.0018, 6/4/2) | 0.999 (-0.0003, 1/9/2) |
| LEADS, 10 random out x ISGAD LOF k=5 | 0.976 (+0.0002, 7/0/5) | 0.162 (+0.0114, 3/3/6) | 0.015 (+0.0014, 4/0/8) | 0.006 (+0.0005, 2/8/2) | 1.000 (+0.0001, 3/8/1) |
| LEADS, 10 random out x ISGAD kNN k=1 | 0.953 (-0.0120, 4/0/8) | 0.116 (-0.0034, 4/3/5) | 0.013 (+0.0009, 4/2/6) | 0.006 (-0.0010, 3/9/0) | 1.000 (-0.0000, 0/10/2) |

Leaving ISGAD's prototype graphs out raises LEADS's growing-benign FPR under every detector (per-cluster
+0.0105, kNN +0.0113), much more than leaving 10 random graphs out
(+0.0037, +0.0009): which graphs are removed matters. On the stream AUC, removing
random graphs costs LEADS's per-cluster and LOF detectors nothing (+0.0001,
+0.0002) but costs kNN and OOF thresholds a comparable amount (random graphs out against the prototypes out)
(kNN -0.0120 against -0.0185, OOF -0.0110 against
-0.0055).

ISGAD representation minus LEADS's vectors under the same detector: as run (LEADS with all training graphs) / with
equal reference sets (mean difference, W/T/L for ISGAD):

| ISGAD cell minus LEADS vectors, same detector | AUC (stream) | mean prefix AUC | FPR (pre-compl.) | benign ever alarmed | FPR (growing benign) | attacks detected |
|---|---|---|---|---|---|---|
| ISGAD d_B (m=10), LEADS stage-wise, per-cluster thr. | -0.0247 (2/0/10) / -0.0174 (5/0/7) | -0.0100 (5/0/7) / -0.0129 (3/0/9) | +0.0173 (1/1/10) / +0.0157 (1/1/10) | +0.0496 (1/0/11) / +0.0177 (2/0/10) | +0.0089 (1/0/11) / -0.0016 (5/0/7) | -0.0050 (0/9/3) / -0.0050 (0/9/3) |
| ISGAD d_B+ (m=10), LEADS stage-wise, per-cluster thr. | -0.0554 (1/0/11) / -0.0480 (4/0/8) | -0.0451 (2/0/10) / -0.0481 (2/0/10) | +0.0129 (0/1/11) / +0.0113 (1/2/9) | +0.0199 (3/1/8) / -0.0120 (6/1/5) | +0.0116 (2/0/10) / +0.0012 (3/0/9) | -0.1454 (0/2/10) / -0.1454 (0/2/10) |
| ISGAD d_B (m=10), LEADS stage-wise, OOF thr. | +0.0013 (5/0/7) / +0.0069 (6/0/6) | -0.0135 (4/0/8) / -0.0152 (3/0/9) | +0.0142 (2/1/9) / +0.0157 (1/1/10) | +0.0230 (4/0/8) / +0.0123 (6/0/6) | +0.0075 (4/0/8) / +0.0015 (6/0/6) | -0.0758 (1/8/3) / -0.0762 (2/7/3) |
| ISGAD d_B+ (m=10), LEADS stage-wise, OOF thr. | +0.0184 (5/0/7) / +0.0239 (5/0/7) | -0.0415 (4/0/8) / -0.0432 (3/0/9) | +0.0064 (4/1/7) / +0.0080 (4/1/7) | -0.0301 (8/1/3) / -0.0409 (10/1/1) | +0.0047 (2/0/10) / -0.0013 (8/0/4) | -0.0775 (0/3/9) / -0.0779 (0/3/9) |
| ISGAD d_B (m=10), ISGAD LOF k=5, OOF thr. | -0.1629 (2/0/10) / -0.1506 (2/0/10) | -0.0244 (5/0/7) / -0.0244 (5/0/7) | +0.0154 (0/1/11) / +0.0141 (0/1/11) | +0.0544 (1/0/11) / +0.0196 (4/0/8) | +0.0134 (1/0/11) / +0.0053 (1/0/11) | -0.0467 (0/9/3) / -0.0462 (1/8/3) |
| ISGAD d_B+ (m=10), ISGAD LOF k=5, OOF thr. | -0.0743 (2/0/10) / -0.0620 (2/0/10) | -0.0514 (3/0/9) / -0.0514 (2/0/10) | +0.0120 (2/1/9) / +0.0108 (2/1/9) | +0.0608 (2/1/9) / +0.0260 (3/0/9) | +0.0159 (0/0/12) / +0.0079 (2/0/10) | -0.1000 (0/3/9) / -0.0996 (0/3/9) |
| ISGAD d_B (m=10), ISGAD kNN k=1, OOF thr. | -0.0272 (4/0/8) / -0.0087 (6/0/6) | -0.0170 (6/0/6) / -0.0168 (6/0/6) | +0.0106 (4/0/8) / +0.0108 (3/0/9) | +0.0331 (1/1/10) / +0.0086 (3/1/8) | +0.0084 (1/0/11) / -0.0029 (4/0/8) | -0.0446 (0/9/3) / -0.0438 (1/8/3) |
| ISGAD d_B+ (m=10), ISGAD kNN k=1, OOF thr. | -0.0043 (7/0/5) / +0.0143 (8/0/4) | -0.0430 (8/0/4) / -0.0428 (9/0/3) | +0.0076 (4/0/8) / +0.0078 (4/0/8) | +0.0415 (0/0/12) / +0.0170 (3/1/8) | +0.0070 (2/0/10) / -0.0043 (6/0/6) | -0.0633 (0/4/8) / -0.0625 (0/4/8) |

Reading:

- With equal reference sets, d_B under LEADS's per-cluster detector still has the lower stream AUC (mean
  -0.0174, median -0.0005, p = 0.380, n = 12), but
  its extra benign alarms shrink from +0.0496 to +0.0177 and its higher
  growing-benign FPR disappears (+0.0089 -> -0.0016). The higher
  FPR before the first complete attack does not move (+0.0173 -> +0.0157,
  1/1/10), nor does the complete-graph AUC.
- Under kNN k = 1 with equal reference sets, d_B+ has the higher stream AUC
  (+0.0143, 8/0/4, p = 0.677, n = 12) but flags more
  benign graphs (3/1/8), has the higher FPR before completion
  (4/0/8) and misses drive-by attacks (0.937 of the attack graphs flagged against
  0.999).
- Under LEADS's out-of-fold thresholds the ISGAD representations also have the higher mean stream AUC with equal
  reference sets (d_B +0.0069, 6/0/6; d_B+
  +0.0239, 5/0/7), because LEADS's own OOF detector collapses on YDC tau 25 / 50 %
  (stream AUC 0.759 / 0.770, also in LEADS's own runs). So 3 of the 8
  same-detector cells have an ISGAD mean above LEADS's, none of them in more than 8 settings of 12, and the
  mean prefix AUC of every ISGAD cell is below LEADS's under the same detector.
- Concatenating d_B to LEADS adds nothing consistent. Against the concat file restricted to its LEADS block (same
  z-scoring, same reference set), adding the d_B block changes the stream AUC by
  -0.0204 (5/0/7) under the per-cluster detector and
  -0.0068 (6/0/6) under kNN. The concat cells' lower
  complete-graph AUC under LEADS's detectors comes from the z-scoring: the LEADS block alone, z-scored, already has
  0.962 against 0.999 unscaled (0/3/9).

**Best against best.** The ISGAD side picks its best cell among 8 (d_B / d_B+ x 4 detectors) on the seed-23 test
results, the LEADS side among 2 (its own detectors): this selection favours ISGAD. The best ISGAD cell, d_B+ x kNN
k = 1, against LEADS x per-cluster:

- as run: stream AUC -0.0085 (7/0/5, p = 0.519, n = 12),
  benign ever flagged -0.0429 (9/0/3);
- equal reference sets: stream AUC -0.0011 (7/0/5), benign ever flagged
  -0.0747 (8/1/3), FPR before completion
  +0.0079 (2/1/9), attacks flagged
  -0.0633 (0/4/8), complete-graph AUC
  -0.0089 (1/5/6).

Its fewer benign alarms are bought with missed attacks: an operating point, not a better ranking. Against LEADS's
vectors with the same kNN detector it flags more benign graphs (as run 0/0/12, equal
reference sets 3/1/8). Against the best LEADS-vector cell (LOF k = 5) its stream AUC is
lower in 1/0/11 settings as run.

## 6. Representation x detector

Means of the 4 x 4 grid (LEADS vectors, d_B, d_B+, concat x the 4 detectors); 2 x 2 = LEADS vectors / d_B x LEADS's
two detectors / ISGAD's two detectors. Each detector family was designed for its own representation (LEADS's
k-medoids for the LEADS embedding; ISGAD's LOF / kNN on ISGAD's features, kNN k = 1 chosen on ISGAD's StreamSpot
ablations), so the split is indicative only.

| LEADS cells | metric | LEADS vec. x LEADS det. | LEADS vec. x ISGAD det. | d_B x LEADS det. | d_B x ISGAD det. | rep. effect | det. effect | interaction | SS share rep / det / inter (4 x 4) |
|---|---|---|---|---|---|---|---|---|---|
| as run | AUC (stream) | 0.950 | 0.970 | 0.938 | 0.875 | -0.0534 | -0.0215 | -0.0833 | 29% / 17% / 54% |
| as run | mean prefix AUC | 0.706 | 0.711 | 0.694 | 0.690 | -0.0162 | +0.0008 | -0.0090 | 95% / 2% / 2% |
| as run | AUC (pre-compl.) | 0.798 | 0.806 | 0.782 | 0.781 | -0.0206 | +0.0038 | -0.0082 | 86% / 7% / 7% |
| as run | FPR (pre-compl.) | 0.007 | 0.006 | 0.023 | 0.019 | +0.0144 | -0.0024 | -0.0027 | 89% / 5% / 6% |
| as run | FPR (growing benign) | 0.018 | 0.013 | 0.027 | 0.024 | +0.0096 | -0.0042 | +0.0027 | 56% / 30% / 15% |
| as run | benign ever alarmed | 0.211 | 0.135 | 0.247 | 0.179 | +0.0400 | -0.0719 | +0.0075 | 15% / 72% / 13% |
| as run | median delay, misses = never | 6,518 | 7,121 | 6,083 | 6,542 | -507 | +531 | -144 | 60% / 3% / 37% |
| as run | AUC@9.7k | 0.742 | 0.781 | 0.756 | 0.743 | -0.0123 | +0.0126 | -0.0523 | 33% / 13% / 53% |
| as run | static AUC (complete graphs) | 1.000 | 1.000 | 0.935 | 0.990 | -0.0369 | +0.0277 | +0.0551 | 40% / 34% / 26% |
| equal reference sets | AUC (stream) | 0.944 | 0.955 | 0.938 | 0.875 | -0.0424 | -0.0260 | -0.0744 | 24% / 17% / 58% |
| equal reference sets | mean prefix AUC | 0.708 | 0.711 | 0.694 | 0.690 | -0.0173 | -0.0004 | -0.0066 | 96% / 2% / 2% |
| equal reference sets | AUC (pre-compl.) | 0.799 | 0.807 | 0.782 | 0.781 | -0.0211 | +0.0040 | -0.0085 | 86% / 7% / 6% |
| equal reference sets | FPR (pre-compl.) | 0.007 | 0.007 | 0.023 | 0.019 | +0.0141 | -0.0022 | -0.0032 | 90% / 5% / 4% |
| equal reference sets | FPR (growing benign) | 0.027 | 0.023 | 0.027 | 0.024 | +0.0006 | -0.0035 | +0.0013 | 5% / 56% / 39% |
| equal reference sets | benign ever alarmed | 0.232 | 0.165 | 0.247 | 0.179 | +0.0145 | -0.0677 | -0.0009 | 3% / 85% / 12% |
| equal reference sets | median delay, misses = never | 6,450 | 7,009 | 6,083 | 6,542 | -417 | +509 | -99 | 59% / 3% / 38% |
| equal reference sets | AUC@9.7k | 0.751 | 0.780 | 0.756 | 0.743 | -0.0162 | +0.0080 | -0.0431 | 38% / 12% / 50% |
| equal reference sets | static AUC (complete graphs) | 0.999 | 1.000 | 0.935 | 0.990 | -0.0369 | +0.0279 | +0.0549 | 40% / 34% / 26% |

- The representation dominates the threshold-free early-ranking metrics, in LEADS's favour: mean prefix AUC
  (96 % / 2 % / 2 % rep / det / interaction with equal reference sets), AUC and FPR before the first complete attack
  (86 % / 7 % / 6 % and 90 % / 5 % / 4 %; these two rest on the first group of 50 graphs, section 7).
- With equal reference sets the representation share vanishes for the growing-benign FPR
  (56 % / 30 % / 15 % as run, 5 % / 56 % / 39 % with equal reference sets) and for benign graphs ever
  flagged (15 % / 72 % / 13 % -> 3 % / 85 % / 12 %).
- On the stream AUC the interaction dominates (24 % / 17 % / 58 % with equal reference sets). It is driven by
  d_B x LOF, which collapses on YDC tau 25 % (stream AUC 0.266, final AUC
  0.168): there, ISGAD's LOF and kNN never flag 94 and
  98 of the 100 drive-by graphs on the d_B states (the reference set has 65 graphs), while
  LEADS's per-cluster detector on the same states misses 4 and the static models separate the
  complete attacks perfectly (static AUC 1.000). The drive-by states are not outlying
  among the benign states of the same size in d_B space for these detectors; the measurements do not say more.
- On benign graphs ever flagged the detector dominates, in favour of ISGAD's detectors.

## 7. Early detection

**The pre-completion metrics rest on 50 graphs.** In every setting, the snapshots before the first complete attack
fall inside the first group of P = 50 test graphs, with 12-42 attacks; GFC, YDC and YDG put the same attack
graphs in that window at the same tau (identical sets: yes). The 12 settings are far from independent on AUC
and FPR before the first complete attack.

**Ranking over the whole prefix curve.** The prefix AUC at 9.7k edges, quoted before as ISGAD's mid-stream advantage,
is one of four stages: d_B's AUC@9.7k is higher under LEADS's detector
(+0.0285, 9/0/3), but its AUC@19.5k is lower
(-0.0729, 1/0/11) and its mean prefix AUC over every stage
q >= 1,024 is lower (0.695 against 0.705 for LEADS,
5/0/7). d_B+ has AUC@4.9k = 0.750 in all 12 settings under all 4
detectors: the Java prefixes are separated and every drive-by prefix is tied with the benign ones.

**Delays per family.** Median edges seen at the first alarm, a never-flagged graph counted as infinitely late:

| cell | Java median delay (mean over settings) | drive-by median delay (mean over the settings where finite) | Java never flagged (12 settings) | drive-by never flagged (12 settings) | settings with drive-by misses | LEADS's median delay (detected only) | median delay, misses = never |
|---|---|---|---|---|---|---|---|
| LEADS x stage-wise per-cluster | 4,096 | 14,918 | 0 | 0 | - | 6,674 | 6,674 |
| LEADS, ISGAD's ref. set x stage-wise per-cluster | 4,096 | 14,918 | 0 | 0 | - | 6,609 | 6,609 |
| ISGAD d_B x stage-wise per-cluster | 4,096 | 16,935 | 0 | 12 | YDC_tau25 4, YDC_tau50 4, YDC_tau75 4 | 5,355 | 6,229 |
| ISGAD d_B+ x stage-wise per-cluster | 4,096 | 24,528 (never in 4) | 0 | 349 | ALL_tau25 67, ALL_tau50 4, ALL_tau75 3, GFC_tau25 2, YDC_tau25 83, YDC_tau50 88, YDC_tau75 90, YDG_tau25 4, YDG_tau50 4, YDG_tau75 4 | 4,811 | 8,227 |
| ISGAD d_B x ISGAD kNN k=1 | 4,096 | 15,970 (never in 1) | 0 | 107 | YDC_tau25 98, YDC_tau50 5, YDC_tau75 4 | 5,083 | 6,593 |
| ISGAD d_B+ x ISGAD kNN k=1 | 4,096 | 21,905 (never in 2) | 0 | 152 | ALL_tau25 75, ALL_tau50 3, ALL_tau75 1, YDC_tau25 62, YDC_tau50 4, YDC_tau75 3, YDG_tau25 3, YDG_tau50 1 | 5,294 | 7,259 |
| LEADS x ISGAD LOF k=5 | 4,520 | 14,918 | 0 | 0 | - | 6,854 | 6,854 |
| LEADS x ISGAD kNN k=1 | 4,096 | 14,918 | 0 | 0 | - | 7,387 | 7,387 |

- Java graphs are flagged after a median of 4,096 edges by LEADS and by every ISGAD cell; no ISGAD cell
  is earlier in any setting (d_B x per-cluster against LEADS x per-cluster:
  0/12/0).
- Drive-by graphs: d_B x per-cluster is never earlier and later in 0/9/3 (W/T/L)
  settings; d_B+ x kNN 0/4/8.
- With every attack counted, the median delay of d_B+ x kNN is 7,259 edges against
  6,674 for LEADS; LEADS's own metric (detected attacks only) gave it 5,294.
- Every miss is a drive-by attack. d_B+ x kNN misses 152 (ALL tau 25 %:
  75, YDC tau 25 %: 62); d_B+ x per-cluster
  349; d_B x kNN 107; d_B x per-cluster
  12. This matches the mimicry finding that the drive-by graphs are almost contained in benign
  browser graphs at the branch level (raw min d_B+ median 1,238 against
  7,117 for benign test graphs).

## 8. Seeds 23-27

The vectors, the graphs and the labels are fixed; the seed changes the stream layout, the k-medoids initialisation
and the folds. These runs measure sensitivity to the layout and the folds, not out-of-sample performance. Mean of
the 12-setting means over the 5 seeds ± sample sd:

| cell | AUC (stream) | AUC (pre-compl.) | FPR (pre-compl.) | benign ever alarmed | attacks detected | mean prefix AUC (q >= 1,024) |
|---|---|---|---|---|---|---|
| LEADS x stage-wise per-cluster | 0.969 ± 0.001 | 0.781 ± 0.011 | 0.011 ± 0.006 | 0.204 ± 0.005 | 1.000 ± 0.000 | 0.704 ± 0.002 |
| ISGAD d_B x stage-wise per-cluster | 0.946 ± 0.005 | 0.771 ± 0.009 | 0.019 ± 0.004 | 0.261 ± 0.006 | 0.995 ± 0.000 | 0.695 ± 0.001 |
| ISGAD d_B+ x ISGAD kNN k=1 | 0.962 ± 0.002 | 0.767 ± 0.013 | 0.013 ± 0.004 | 0.163 ± 0.005 | 0.947 ± 0.010 | 0.671 ± 0.000 |
| LEADS x ISGAD LOF k=5 | 0.976 ± 0.002 | 0.787 ± 0.010 | 0.010 ± 0.004 | 0.148 ± 0.003 | 1.000 ± 0.000 | 0.709 ± 0.000 |
| LEADS x ISGAD kNN k=1 | 0.966 ± 0.001 | 0.796 ± 0.011 | 0.008 ± 0.004 | 0.121 ± 0.003 | 1.000 ± 0.000 | 0.714 ± 0.000 |
| LEADS, ISGAD's ref. set x stage-wise per-cluster | 0.963 ± 0.001 | 0.782 ± 0.010 | 0.012 ± 0.005 | 0.232 ± 0.003 | 1.000 ± 0.000 | 0.707 ± 0.001 |
| LEADS, ISGAD's ref. set x ISGAD LOF k=5 | 0.966 ± 0.010 | 0.788 ± 0.010 | 0.010 ± 0.004 | 0.184 ± 0.007 | 1.000 ± 0.000 | 0.709 ± 0.000 |
| LEADS, ISGAD's ref. set x ISGAD kNN k=1 | 0.945 ± 0.003 | 0.795 ± 0.011 | 0.008 ± 0.004 | 0.154 ± 0.008 | 0.997 ± 0.005 | 0.714 ± 0.000 |
| LEADS x stage-wise per-cluster (LEADS's own runs) | 0.968 ± 0.001 | 0.781 ± 0.011 | 0.012 ± 0.006 | 0.206 ± 0.007 | 1.000 ± 0.000 | 0.704 ± 0.002 |

- Seed 23 is LEADS's best seed on FPR before the first complete attack: 0.011 ± 0.006 over the five seeds
  against 0.005 at seed 23. Over the five seeds d_B x per-cluster has 0.019 ± 0.004 and
  d_B+ x kNN 0.013 ± 0.004. Seed-averaged per setting and paired: d_B +0.0073 (2/0/10),
  d_B+ x kNN +0.0019 (5/0/7) (a tie); by seed, d_B+ x kNN goes from
  +0.0095 (2/1/9) at seed 23 to -0.0065 (10/1/1) at seed 26.
- d_B x per-cluster has the lower mean stream AUC and flags more benign graphs at every seed (seed-averaged, as run:
  -0.0229 (3/0/9) and +0.0564 (0/1/11); equal reference sets:
  -0.0169 (5/0/7) and +0.0288 (2/0/10)).
- d_B+ x kNN against LEADS x per-cluster: the mean stream AUC is lower at every seed while the settings split (as
  run -0.0085 (7/0/5) at seed 23, -0.0079 (6/0/6) at seed 27; equal reference sets, seed-averaged
  -0.0014 (7/0/5)): a tie. It flags fewer benign graphs
  (-0.0683 (9/0/3) with equal reference sets) and misses attacks at every seed
  (attacks flagged 0.947 ± 0.010).
- ISGAD's detectors on LEADS's vectors flag fewer benign graphs at every seed (seed-averaged as run: LOF
  -0.0560 (11/0/1), kNN -0.0831 (12/0/0); equal reference sets: LOF
  -0.0475 (9/0/3), kNN -0.0777 (12/0/0)). LOF also has the higher
  stream AUC at every seed as run (+0.0073 (11/0/1)); with equal reference sets the gain is smaller
  (+0.0028 (11/0/1)), and at seed 27 the mean is lower
  (-0.0147 (11/0/1): one setting collapses while the other 11 improve).

## 9. Mimicry and dilution

Details in `mimicry/MIMICRY.md` (predictions written before the runs, negative controls of the same composition,
graph 574 kept out of every training, prototype, reference and test set).

- NDSS evasion graphs (graph 574 followed by a drive-by graph): LEADS flags
  0.00 of them on a state with attack edges; every ISGAD detector flags
  1.00, but it also flags 1.00 of the controls where a benign
  tail replaces the attack. ISGAD reacts to the composition and the size, not to the attack.
- Dilution (attack preceded by k x |attack| benign edges): at k = 1, LEADS stage-wise flags
  1.00 of the attacks and 1.00 of the matched controls, ISGAD d_B kNN
  1.00 and 1.00. Only at k = 0 is detection specific to the attack, for both.
- LEADS ranks the padded attacks above the controls better on complete graphs (AUC at k = 1:
  0.695 against 0.315 for ISGAD d_B kNN); ISGAD's stage-wise detectors have
  lower benign FPR on that protocol (d_B+ kNN 0.12 against
  0.60 for LEADS, 25 benign graphs).
- d_B+ is monotone in the data: 0 of 1,501 trajectories decrease, 0 of
  1,100 padded graphs score below their attack alone. But the attacks alone score below every
  benign graph (raw min d_B+ median 1,238 for drive-by, 113.75 for Java, threshold
  53,360), so raw d_B+ with a fixed threshold flags 0.00 of the
  attacks at every k.

## 10. Cost

From `COST.md` (one core, the same per-edge work on both sides, LEADS measured on its own unmodified objects, setting
ALL tau 75 %, 14 graphs). The CPU table of `HEAD2HEAD.md` is indicative only: its LEADS figure includes file parsing
and its ISGAD figure only `StreamGED.add_edges`, on a shared machine.

- Throughput: LEADS 4.14 M edges/s, ISGAD d_B 38.7 k edges/s, d_B+ 51.7 k edges/s (m = 10): ISGAD is
  107 x slower for d_B (68-250 x per graph) and 80 x for d_B+; linear in m
  (53 x at m = 5, 222 x at m = 20).
- Memory per graph: 71.9 MiB for ISGAD (m = 10) against 3.3 MiB for LEADS (21 x).
- Incrementality buys no throughput on this protocol: recomputing d_B / d_B+ from scratch at LEADS's stages costs
  0.91-1.81 x the incremental engine run over every edge. Every metric here is evaluated at grid stages,
  so the per-edge exactness that ISGAD pays for is used by none of them.

## 11. What the paper can claim / cannot claim

**Can claim** (with the numbers above):

1. ISGAD maintains d_B / d_B+ exactly, edge by edge (the values equal recomputation at every stage; COST.md), at
   38.7 k edges/s per core for d_B with m = 10.
2. Conditioning detection on the stage of a growing graph removes the false positives of a detector trained on
   complete graphs: against the published LEADS detector, every ISGAD cell lowers the FPR before the first complete
   attack from 1.000 to 0.014-0.023 and benign graphs ever flagged from 1.000 to
   0.153-0.254, and raises the AUC before completion from 0.630 to
   0.763-0.786 (12 of 12 settings each). This must be stated together with the fact that LEADS's own
   stage-wise mode gets the same gain, with better numbers.
3. Stage-wise LOF / kNN detectors with out-of-fold quantile thresholds, run on LEADS's vectors, flag fewer benign
   graphs than LEADS's per-cluster thresholds: kNN 0.120 against 0.204
   (11/1/0; equal reference sets 12/0/0), at every seed, still flagging every attack graph
   as run (attacks flagged 1.000 ± 0.000 over the seeds; 0.997 ± 0.005 with equal reference sets).
   This is a detector result at another operating point, not a result about the GED representation.
4. d_B+ is monotone under supergraphs in the data (0 violations), and this does not give robustness to mimicry or
   dilution on StreamSpot: the negative result is shared with LEADS.
5. The cost: two orders of magnitude more CPU per edge than LEADS and 21 x its memory.

**Cannot claim:**

1. That ISGAD's representation beats LEADS's on StreamSpot. With the same detector and the same reference graphs,
   the mean prefix AUC and the complete-graph AUC of every ISGAD cell are below LEADS's; the stream AUC is higher on
   average in 3 of 8 cells (both representations under LEADS's OOF thresholds, whose LEADS cell collapses on YDC, and
   d_B+ x kNN), never in more than 8 settings of 12, and those cells flag fewer of the attack graphs
   (0.922, 0.921 and 0.937 against 0.999 and 0.999).
2. Earlier detection: per family, no ISGAD cell is earlier than LEADS in any setting.
3. A better mid-stream ranking: the AUC@9.7k gain is one stage; the mean prefix AUC is lower.
4. A lower false-positive rate before completion than LEADS's stage-wise detector: d_B's is higher at every seed
   (+0.0073 (2/0/10) seed-averaged); d_B+ x kNN ties.
5. Robustness to mimicry or dilution, for either method.
6. A throughput advantage from incrementality on LEADS's stage grid.
7. Statistical significance across the 12 settings: they share graphs (all 200 attacks in every test set, nested
   training sets, identical first-group attacks across GFC / YDC / YDG), so the p-values are descriptive.
8. That the comparison is free of tuning on test labels: kNN k = 1 and the d_B view were chosen on ISGAD's own
   StreamSpot ablations, the best ISGAD cell on the seed-23 test results; LEADS's M = 25 and its stage-wise options
   were also set on StreamSpot.

## 12. Verification round: what changed

Fixed (re-run or recomputed):

- Reference sets: control cells `leads-eqref` (ISGAD's prototypes out of LEADS's reference sets) and `leads-randref`
  (10 random graphs out) under the 4 detectors, seeds 24-27 for three `leads-eqref` cells; every comparison is
  given as run and with equal reference sets, including the 2 x 2.
- Delays: per-family medians that count never-flagged attacks, and the fraction of attacks flagged within q edges,
  replace LEADS's detected-only median in every claim; the "earlier first alarm" claim is withdrawn.
- FPR before completion: quoted over the 5 seeds; seed 23 is LEADS's best seed on it.
- First-group window: the pre-completion metrics are labelled as resting on the first 50 graphs, with the shared
  attack sets measured.
- Early ranking: mean prefix AUC over the stage grid added; the AUC@9.7k claim is withdrawn.
- Baseline naming: the published LEADS (original) and LEADS's unpublished stage-wise mode are reported separately.
- Misses: listed per setting and family.
- concat: the LEADS-block control separates the d_B block from the z-scoring.
- Best-against-best wording: the selection favours ISGAD (8 candidates against 2).
- Label-informed hyper-parameters listed on both sides.
- p-values: exact signed-rank test on the non-zero differences, with their number, instead of scipy's normal
  approximation when there are zero differences.
- End-of-stream (final) AUC added next to the static AUC; both static numbers of d_B are in the main table.
- Cost: COST.md's controlled ratios replace the head-to-head CPU ratio as the cost comparison.
- MIMICRY.md: two over-general sentences restricted to the detectors they hold for, and a "where LEADS is better"
  paragraph with Fisher tests on the benign FPR.

Rejected: none of the verifier issues was found false; every verifier number re-measured here (equal-reference
cells, delays, seed spreads, misses) was reproduced. Two readings were refined rather than adopted as stated: the
random-graph control has its own fixed draw (`leads-randref`), and with it removing random graphs costs LEADS's kNN
and OOF detectors stream AUC too (section 5), so "the effect comes only from which graphs are removed" holds for the
per-cluster and LOF detectors and for the growing-benign FPR, not everywhere; and drive-by delays count a
never-flagged graph as later, so d_B+ x kNN is later than LEADS in 8 settings (the verifier counted 6 on finite
medians).

Not done (open):

- A matched-operating-point comparison (benign graphs ever flagged against attacks flagged, sweeping the
  thresholds) of LEADS's and ISGAD's detectors: the benign-alarm gain of ISGAD's detectors is at another operating
  point.
- A graph-level resampling test (bootstrap of test graphs within a setting) to replace the descriptive
  signed-rank p-values over settings that share graphs.
- An explanation of why the d_B drive-by states on YDC tau 25 % are not outlying for ISGAD's LOF / kNN detectors
  beyond the measurements in section 6.

## 13. Regenerating every result

From `/home/kiouche/incremental-approximate-ged`, with `PYTHONPATH=src` and the project's Python environment
(numba, POT, scikit-learn, scipy, the `leads` package of the LEADS repository at `../leads-master`); RUNS and
SCRATCH are directories outside the repository (the runs used here are under the session scratch directory
`impl3/leads-reference/runs` and `impl3/evaluate/runs`, the defaults of `leads_protocol_run.py`):

```
# LEADS's own runs (the LEADS repository is only read and run): seed 23 x 3 detectors, seeds 24-27 stage-wise
JOBS=3 LEADS_ROOT=../leads-master bash scripts/leads_protocol_leads_runs.sh RUNS
python scripts/leads_protocol_leads_reference.py --runs RUNS --out results/leads_protocol/leads_reference
# vector files: LEADS's (vectors/leads) and ISGAD's (vectors/isgad-dB, isgad-dBplus, isgad-raw)
python scripts/leads_protocol_leads_vectors.py --runs RUNS/seed23 --work SCRATCH/leads-vectors --jobs 3
python scripts/leads_protocol_vectors.py --workers 9 --leads-runs RUNS/seed23
# harness gate in exact mode (4 runs) and the parsing check
python scripts/leads_protocol_gate.py --work SCRATCH/gate --out results/leads_protocol/gate/gate.json
python scripts/leads_protocol_gate.py --work SCRATCH/gate --settings ALL:0.75 --modes --parsing \
    --out results/leads_protocol/gate/parsing.json
# head-to-head (run directories in --runs-dir, LEADS's runs in --leads-runs)
R="python scripts/leads_protocol_run.py --runs-dir SCRATCH/evaluate/runs --leads-runs RUNS"
$R concat
$R controls
$R grid --workers 12
$R gate
$R seeds --workers 12 --best isgad-dBplus:knn-k1 \
    --extra leads:lof-k5 leads:knn-k1 leads-eqref:leads-cluster leads-eqref:lof-k5 leads-eqref:knn-k1
$R ties --workers 12
$R tables                    # HEAD2HEAD.md, head2head.json, RESULTS.md
# cost (COST.md, cost.json; --phases report rebuilds them from the stored raw files in seconds)
python scripts/bench_leads_vs_isgad.py --leads-run RUNS/seed23/stagewise/streamspot_ALL_tau75_M25_seed23_stagewise \
    --pairs-cache SCRATCH/pairs_dB.tsv --workers 12
# mimicry and dilution (MIMICRY.md, mimicry_results.json)
python scripts/run_mimicry_leads.py all --work SCRATCH/mimicry --out results/leads_protocol/mimicry --workers 2
```

Large generated files are git-ignored: the vector files (`results/leads_protocol/vectors/`), the cost work directory
(`results/leads_protocol/work/`) and the per-run records (`results/leads_protocol/head2head/runs/`); the run
directories themselves (snapshots) stay outside the repository (`--runs-dir`).
