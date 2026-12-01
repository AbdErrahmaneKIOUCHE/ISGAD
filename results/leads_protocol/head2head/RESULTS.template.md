# ISGAD against LEADS on LEADS's own StreamSpot protocol

Final reading of the head-to-head, after the verification round. Every number in this file is filled in by
`scripts/leads_protocol_run.py tables` from the run records (`head2head/runs/`) and the JSON files of the gate, the
cost benchmark and the mimicry study (template: `head2head/RESULTS.template.md`). All tables are in `HEAD2HEAD.md`,
all values in `head2head.json`. Seed 23 and means over the 12 settings unless stated; "W/T/L" counts the settings
won / tied / lost by the second cell of a comparison; p is an exact signed-rank test on the non-zero differences
(n of them), descriptive only, because the 12 settings share graphs.

## In short

- **As a representation, ISGAD does not beat LEADS on LEADS's protocol.** With LEADS's stage-wise detector and the
  same reference graphs on both sides, d_B has a lower stream AUC ({{m:isgad-dB|leads-cluster:auc_stream}} against
  {{m:leads-eqref|leads-cluster:auc_stream}} for LEADS, W/T/L for d_B {{w:leads-eqref|leads-cluster:isgad-dB|leads-cluster:auc_stream}}), a
  higher false-positive rate before the first complete attack ({{w:leads-eqref|leads-cluster:isgad-dB|leads-cluster:fpr_pre}}), a lower mean
  prefix AUC ({{w:leads-eqref|leads-cluster:isgad-dB|leads-cluster:auc_prefix_mean}}) and a lower AUC on complete graphs
  ({{w:leads-eqref|leads-cluster:isgad-dB|leads-cluster:static_auc}}).
  d_B+ never flags {{tot:isgad-dBplus|knn-k1:missed_driveby}} to {{tot:isgad-dBplus|leads-cluster:missed_driveby}} drive-by attack instances
  (sum over the 12 settings), which LEADS always flags.
- **Part of the gap reported before this round was not the representation.** The ISGAD cells left ISGAD's 10
  prototype graphs out of their reference sets, the LEADS cells did not. These graphs are the most spread-out benign
  training graphs (farthest-point selection); leaving them out of LEADS's own reference sets lowers LEADS's stream
  AUC from {{m:leads|leads-cluster:auc_stream}} to {{m:leads-eqref|leads-cluster:auc_stream}} and raises its benign alarms from {{m:leads|leads-cluster:benign_ever}}
  to {{m:leads-eqref|leads-cluster:benign_ever}}. Leaving 10 random training graphs out instead changes LEADS x per-cluster much less
  ({{m:leads-randref|leads-cluster:auc_stream}} / {{m:leads-randref|leads-cluster:benign_ever}}); under kNN and OOF thresholds it also lowers LEADS's stream AUC, so there part
  of the effect is the smaller reference set. All comparisons below are given both ways.
- **ISGAD is never earlier.** The "earlier first alarm" reported before came from LEADS's delay metric, a median
  over the detected attacks only: an ISGAD cell that misses drive-by attacks looks faster. Per attack family, no ISGAD
  cell flags Java or drive-by attacks earlier than LEADS in any setting.
- **The stage-wise detector, not the GED representation, is what carries over.** ISGAD's stage detectors (LOF k = 5
  or kNN k = 1 with out-of-fold quantile thresholds), run on LEADS's own vectors, flag fewer benign graphs than
  LEADS's per-cluster thresholds: {{m:leads|knn-k1:benign_ever}} against {{m:leads|leads-cluster:benign_ever}} with kNN
  ({{w:leads|leads-cluster:leads|knn-k1:benign_ever}}), still flagging every attack graph, and fewer benign alarms at every seed and with
  either reference set. These detectors are generic and they work at another operating point, so this is a detector
  result, not a result about d_B.
- **Against the published LEADS detector** (clusters of complete graphs, applied to growing graphs), every ISGAD cell
  is far better before completion: false-positive rate before the first complete attack
  {{m:LEADS-ref|original:fpr_pre}} against {{m:isgad-dB|leads-cluster:fpr_pre}} (d_B) and benign graphs ever flagged {{m:LEADS-ref|original:benign_ever}}
  against {{m:isgad-dB|leads-cluster:benign_ever}}. That gain comes from conditioning on the stage, which LEADS's own (unpublished)
  stage-wise mode has as well, with better numbers than ISGAD.
- **Cost and mimicry.** ISGAD costs {{c:cost_dB_m10}} x LEADS's CPU per edge (d_B, m = 10) and {{c:cost_mem_ratio}} x its memory per graph;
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
  {{j:h2h:gate/num_runs}} runs (12 settings x per-cluster and out-of-fold thresholds): {{j:h2h:gate/differing_summary_fields}} differing summary
  fields out of {{j:h2h:gate/summary_fields_compared:,}}, {{j:h2h:gate/differing_decisions:,}} differing decisions out of
  {{j:h2h:gate/decisions_compared:,}} (test graph x snapshot), {{j:h2h:gate/differing_float32_scores}} differing float32 scores. The
  complete-graph models differ only in the last bits (LEADS clusters a batch embedding, the vector files hold the
  streaming one): same clusters, centroids within {{j:h2h:gate/max_abs_centroid_diff:.2g}}, thresholds within
  {{j:h2h:gate/max_abs_threshold_diff:.2g}}.
- In exact mode (`results/leads_protocol/gate/gate.json`, 4 runs) the run files are byte-identical to `leads run`'s.
- Parsing: ISGAD and LEADS read the same {{j:parse:parsing/graphs_in_file}} graphs and {{j:parse:parsing/edges_file:,}} edges, with 0 count
  mismatches and identical per-graph arrays.
- Ties: every run ({{c:ties_runs}}: the whole grid, the controls, the seed runs and LEADS's own seed-23 runs) was
  re-evaluated with every AUC / AP computed on scores rounded to 9 significant digits. The mean prefix AUC is
  reported on the rounded scores; LEADS's own metrics are reported as LEADS computes them. Runs where the rounded and
  the raw ranking give a different reported number (for the mean prefix AUC, the raw value is the one not
  reported): {{c:ties_changed}} ({{c:ties_by_metric}}); at 3 decimals: {{c:ties_changed3}}
  ({{c:ties_metrics3}}); non-ranking fields changed: {{c:ties_nonranking}}. All of them use LEADS's embedding
  (representations: {{c:ties_reps}}): early states whose LEADS vectors differ only by float noise. Runs of d_B / d_B+
  cells with a change: {{c:ties_isgad}}.

## 3. Main head-to-head table

Mean ± sd over the 12 settings (seed 23). "LEADS, ISGAD's ref. set" = LEADS's vectors with ISGAD's 10 prototype
graphs left out of the reference sets, i.e. the same reference graphs as every ISGAD cell. Median delay counts a
never-flagged attack as infinitely late. `final AUC` = the deployed detector's scores at the end of the stream
(LEADS's Table 4 setting); static AUC = complete test graphs scored by each detector's own complete-graph model.

{{block:main}}

## 4. Per setting (key cells)

Each cell lists LEADS x stage-wise per-cluster / the same with ISGAD's reference set / ISGAD d_B x stage-wise
per-cluster / ISGAD d_B+ x kNN k = 1 (the best ISGAD cell on the mean stream AUC).

{{block:per_setting}}

## 5. Same detector, as run and with equal reference sets

Reference-set controls: LEADS's vectors with ISGAD's 10 prototype graphs, or 10 random training graphs, left out of
every reference set. Value, then the difference to LEADS with all training graphs and its W/T/L:

{{block:refset}}

Leaving ISGAD's prototype graphs out raises LEADS's growing-benign FPR under every detector (per-cluster
{{d:leads|leads-cluster:leads-eqref|leads-cluster:fpr_growing}}, kNN {{d:leads|knn-k1:leads-eqref|knn-k1:fpr_growing}}), much more than leaving 10 random graphs out
({{d:leads|leads-cluster:leads-randref|leads-cluster:fpr_growing}}, {{d:leads|knn-k1:leads-randref|knn-k1:fpr_growing}}): which graphs are removed matters. On the stream AUC, removing
random graphs costs LEADS's per-cluster and LOF detectors nothing ({{d:leads|leads-cluster:leads-randref|leads-cluster:auc_stream}},
{{d:leads|lof-k5:leads-randref|lof-k5:auc_stream}}) but costs kNN and OOF thresholds a comparable amount (random graphs out against the prototypes out)
(kNN {{d:leads|knn-k1:leads-randref|knn-k1:auc_stream}} against {{d:leads|knn-k1:leads-eqref|knn-k1:auc_stream}}, OOF {{d:leads|leads-oof:leads-randref|leads-oof:auc_stream}} against
{{d:leads|leads-oof:leads-eqref|leads-oof:auc_stream}}).

ISGAD representation minus LEADS's vectors under the same detector: as run (LEADS with all training graphs) / with
equal reference sets (mean difference, W/T/L for ISGAD):

{{block:same_detector}}

Reading:

- With equal reference sets, d_B under LEADS's per-cluster detector still has the lower stream AUC (mean
  {{d:leads-eqref|leads-cluster:isgad-dB|leads-cluster:auc_stream}}, median {{md:leads-eqref|leads-cluster:isgad-dB|leads-cluster:auc_stream}}, {{p:leads-eqref|leads-cluster:isgad-dB|leads-cluster:auc_stream}}), but
  its extra benign alarms shrink from {{d:leads|leads-cluster:isgad-dB|leads-cluster:benign_ever}} to {{d:leads-eqref|leads-cluster:isgad-dB|leads-cluster:benign_ever}} and its higher
  growing-benign FPR disappears ({{d:leads|leads-cluster:isgad-dB|leads-cluster:fpr_growing}} -> {{d:leads-eqref|leads-cluster:isgad-dB|leads-cluster:fpr_growing}}). The higher
  FPR before the first complete attack does not move ({{d:leads|leads-cluster:isgad-dB|leads-cluster:fpr_pre}} -> {{d:leads-eqref|leads-cluster:isgad-dB|leads-cluster:fpr_pre}},
  {{w:leads-eqref|leads-cluster:isgad-dB|leads-cluster:fpr_pre}}), nor does the complete-graph AUC.
- Under kNN k = 1 with equal reference sets, d_B+ has the higher stream AUC
  ({{d:leads-eqref|knn-k1:isgad-dBplus|knn-k1:auc_stream}}, {{w:leads-eqref|knn-k1:isgad-dBplus|knn-k1:auc_stream}}, {{p:leads-eqref|knn-k1:isgad-dBplus|knn-k1:auc_stream}}) but flags more
  benign graphs ({{w:leads-eqref|knn-k1:isgad-dBplus|knn-k1:benign_ever}}), has the higher FPR before completion
  ({{w:leads-eqref|knn-k1:isgad-dBplus|knn-k1:fpr_pre}}) and misses drive-by attacks ({{m:isgad-dBplus|knn-k1:attacks_detected}} of the attack graphs flagged against
  {{m:leads-eqref|knn-k1:attacks_detected}}).
- Under LEADS's out-of-fold thresholds the ISGAD representations also have the higher mean stream AUC with equal
  reference sets (d_B {{d:leads-eqref|leads-oof:isgad-dB|leads-oof:auc_stream}}, {{w:leads-eqref|leads-oof:isgad-dB|leads-oof:auc_stream}}; d_B+
  {{d:leads-eqref|leads-oof:isgad-dBplus|leads-oof:auc_stream}}, {{w:leads-eqref|leads-oof:isgad-dBplus|leads-oof:auc_stream}}), because LEADS's own OOF detector collapses on YDC tau 25 / 50 %
  (stream AUC {{v:leads|leads-oof:auc_stream:YDC_tau25}} / {{v:leads|leads-oof:auc_stream:YDC_tau50}}, also in LEADS's own runs). So 3 of the 8
  same-detector cells have an ISGAD mean above LEADS's, none of them in more than 8 settings of 12, and the
  mean prefix AUC of every ISGAD cell is below LEADS's under the same detector.
- Concatenating d_B to LEADS adds nothing consistent. Against the concat file restricted to its LEADS block (same
  z-scoring, same reference set), adding the d_B block changes the stream AUC by
  {{d:concat-leadsblock|leads-cluster:concat|leads-cluster:auc_stream}} ({{w:concat-leadsblock|leads-cluster:concat|leads-cluster:auc_stream}}) under the per-cluster detector and
  {{d:concat-leadsblock|knn-k1:concat|knn-k1:auc_stream}} ({{w:concat-leadsblock|knn-k1:concat|knn-k1:auc_stream}}) under kNN. The concat cells' lower
  complete-graph AUC under LEADS's detectors comes from the z-scoring: the LEADS block alone, z-scored, already has
  {{m:concat-leadsblock|leads-cluster:static_auc}} against {{m:leads-eqref|leads-cluster:static_auc}} unscaled ({{w:leads-eqref|leads-cluster:concat-leadsblock|leads-cluster:static_auc}}).

**Best against best.** The ISGAD side picks its best cell among 8 (d_B / d_B+ x 4 detectors) on the seed-23 test
results, the LEADS side among 2 (its own detectors): this selection favours ISGAD. The best ISGAD cell, d_B+ x kNN
k = 1, against LEADS x per-cluster:

- as run: stream AUC {{d:leads|leads-cluster:isgad-dBplus|knn-k1:auc_stream}} ({{w:leads|leads-cluster:isgad-dBplus|knn-k1:auc_stream}}, {{p:leads|leads-cluster:isgad-dBplus|knn-k1:auc_stream}}),
  benign ever flagged {{d:leads|leads-cluster:isgad-dBplus|knn-k1:benign_ever}} ({{w:leads|leads-cluster:isgad-dBplus|knn-k1:benign_ever}});
- equal reference sets: stream AUC {{d:leads-eqref|leads-cluster:isgad-dBplus|knn-k1:auc_stream}} ({{w:leads-eqref|leads-cluster:isgad-dBplus|knn-k1:auc_stream}}), benign ever flagged
  {{d:leads-eqref|leads-cluster:isgad-dBplus|knn-k1:benign_ever}} ({{w:leads-eqref|leads-cluster:isgad-dBplus|knn-k1:benign_ever}}), FPR before completion
  {{d:leads-eqref|leads-cluster:isgad-dBplus|knn-k1:fpr_pre}} ({{w:leads-eqref|leads-cluster:isgad-dBplus|knn-k1:fpr_pre}}), attacks flagged
  {{d:leads-eqref|leads-cluster:isgad-dBplus|knn-k1:attacks_detected}} ({{w:leads-eqref|leads-cluster:isgad-dBplus|knn-k1:attacks_detected}}), complete-graph AUC
  {{d:leads-eqref|leads-cluster:isgad-dBplus|knn-k1:static_auc}} ({{w:leads-eqref|leads-cluster:isgad-dBplus|knn-k1:static_auc}}).

Its fewer benign alarms are bought with missed attacks: an operating point, not a better ranking. Against LEADS's
vectors with the same kNN detector it flags more benign graphs (as run {{w:leads|knn-k1:isgad-dBplus|knn-k1:benign_ever}}, equal
reference sets {{w:leads-eqref|knn-k1:isgad-dBplus|knn-k1:benign_ever}}). Against the best LEADS-vector cell (LOF k = 5) its stream AUC is
lower in {{w:leads|lof-k5:isgad-dBplus|knn-k1:auc_stream}} settings as run.

## 6. Representation x detector

Means of the 4 x 4 grid (LEADS vectors, d_B, d_B+, concat x the 4 detectors); 2 x 2 = LEADS vectors / d_B x LEADS's
two detectors / ISGAD's two detectors. Each detector family was designed for its own representation (LEADS's
k-medoids for the LEADS embedding; ISGAD's LOF / kNN on ISGAD's features, kNN k = 1 chosen on ISGAD's StreamSpot
ablations), so the split is indicative only.

{{block:twobytwo}}

- The representation dominates the threshold-free early-ranking metrics, in LEADS's favour: mean prefix AUC
  ({{ss:leads-eqref:auc_prefix_mean}} rep / det / interaction with equal reference sets), AUC and FPR before the first complete attack
  ({{ss:leads-eqref:auc_pre}} and {{ss:leads-eqref:fpr_pre}}; these two rest on the first group of 50 graphs, section 7).
- With equal reference sets the representation share vanishes for the growing-benign FPR
  ({{ss:leads:fpr_growing}} as run, {{ss:leads-eqref:fpr_growing}} with equal reference sets) and for benign graphs ever
  flagged ({{ss:leads:benign_ever}} -> {{ss:leads-eqref:benign_ever}}).
- On the stream AUC the interaction dominates ({{ss:leads-eqref:auc_stream}} with equal reference sets). It is driven by
  d_B x LOF, which collapses on YDC tau 25 % (stream AUC {{v:isgad-dB|lof-k5:auc_stream:YDC_tau25}}, final AUC
  {{v:isgad-dB|lof-k5:final_auc:YDC_tau25}}): there, ISGAD's LOF and kNN never flag {{v:isgad-dB|lof-k5:missed_driveby:YDC_tau25}} and
  {{v:isgad-dB|knn-k1:missed_driveby:YDC_tau25}} of the 100 drive-by graphs on the d_B states (the reference set has 65 graphs), while
  LEADS's per-cluster detector on the same states misses {{v:isgad-dB|leads-cluster:missed_driveby:YDC_tau25}} and the static models separate the
  complete attacks perfectly (static AUC {{v:isgad-dB|lof-k5:static_auc:YDC_tau25}}). The drive-by states are not outlying
  among the benign states of the same size in d_B space for these detectors; the measurements do not say more.
- On benign graphs ever flagged the detector dominates, in favour of ISGAD's detectors.

## 7. Early detection

**The pre-completion metrics rest on 50 graphs.** In every setting, the snapshots before the first complete attack
fall inside the first group of P = {{c:fg_graphs}} test graphs, with {{c:fg_attacks}} attacks; GFC, YDC and YDG put the same attack
graphs in that window at the same tau (identical sets: {{c:fg_same}}). The 12 settings are far from independent on AUC
and FPR before the first complete attack.

**Ranking over the whole prefix curve.** The prefix AUC at 9.7k edges, quoted before as ISGAD's mid-stream advantage,
is one of four stages: d_B's AUC@9.7k is higher under LEADS's detector
({{d:leads|leads-cluster:isgad-dB|leads-cluster:auc_9.7k}}, {{w:leads|leads-cluster:isgad-dB|leads-cluster:auc_9.7k}}), but its AUC@19.5k is lower
({{d:leads|leads-cluster:isgad-dB|leads-cluster:auc_19.5k}}, {{w:leads|leads-cluster:isgad-dB|leads-cluster:auc_19.5k}}) and its mean prefix AUC over every stage
q >= 1,024 is lower ({{m:isgad-dB|leads-cluster:auc_prefix_mean}} against {{m:leads|leads-cluster:auc_prefix_mean}} for LEADS,
{{w:leads|leads-cluster:isgad-dB|leads-cluster:auc_prefix_mean}}). d_B+ has AUC@4.9k = {{m:isgad-dBplus|leads-cluster:auc_4.9k}} in all 12 settings under all 4
detectors: the Java prefixes are separated and every drive-by prefix is tied with the benign ones.

**Delays per family.** Median edges seen at the first alarm, a never-flagged graph counted as infinitely late:

{{block:families}}

- Java graphs are flagged after a median of {{m:leads|leads-cluster:delay_java}} edges by LEADS and by every ISGAD cell; no ISGAD cell
  is earlier in any setting (d_B x per-cluster against LEADS x per-cluster:
  {{w:leads|leads-cluster:isgad-dB|leads-cluster:delay_java}}).
- Drive-by graphs: d_B x per-cluster is never earlier and later in {{w:leads|leads-cluster:isgad-dB|leads-cluster:delay_driveby}} (W/T/L)
  settings; d_B+ x kNN {{w:leads|leads-cluster:isgad-dBplus|knn-k1:delay_driveby}}.
- With every attack counted, the median delay of d_B+ x kNN is {{m:isgad-dBplus|knn-k1:delay_all}} edges against
  {{m:leads|leads-cluster:delay_all}} for LEADS; LEADS's own metric (detected attacks only) gave it {{m:isgad-dBplus|knn-k1:delay}}.
- Every miss is a drive-by attack. d_B+ x kNN misses {{tot:isgad-dBplus|knn-k1:missed_driveby}} (ALL tau 25 %:
  {{v:isgad-dBplus|knn-k1:missed_driveby:ALL_tau25}}, YDC tau 25 %: {{v:isgad-dBplus|knn-k1:missed_driveby:YDC_tau25}}); d_B+ x per-cluster
  {{tot:isgad-dBplus|leads-cluster:missed_driveby}}; d_B x kNN {{tot:isgad-dB|knn-k1:missed_driveby}}; d_B x per-cluster
  {{tot:isgad-dB|leads-cluster:missed_driveby}}. This matches the mimicry finding that the drive-by graphs are almost contained in benign
  browser graphs at the branch level (raw min d_B+ median {{j:mim:isgad/raw_min_summary/driveby/median:,.0f}} against
  {{j:mim:isgad/raw_min_summary/benign_test/median:,.0f}} for benign test graphs).

## 8. Seeds 23-27

The vectors, the graphs and the labels are fixed; the seed changes the stream layout, the k-medoids initialisation
and the folds. These runs measure sensitivity to the layout and the folds, not out-of-sample performance. Mean of
the 12-setting means over the 5 seeds ± sample sd:

{{block:seeds}}

- Seed 23 is LEADS's best seed on FPR before the first complete attack: {{s:leads|leads-cluster:fpr_pre}} over the five seeds
  against {{m:leads|leads-cluster:fpr_pre}} at seed 23. Over the five seeds d_B x per-cluster has {{s:isgad-dB|leads-cluster:fpr_pre}} and
  d_B+ x kNN {{s:isgad-dBplus|knn-k1:fpr_pre}}. Seed-averaged per setting and paired: d_B {{sa:leads|leads-cluster:isgad-dB|leads-cluster:fpr_pre}},
  d_B+ x kNN {{sa:leads|leads-cluster:isgad-dBplus|knn-k1:fpr_pre}} (a tie); by seed, d_B+ x kNN goes from
  {{ps:leads|leads-cluster:isgad-dBplus|knn-k1:fpr_pre:23}} at seed 23 to {{ps:leads|leads-cluster:isgad-dBplus|knn-k1:fpr_pre:26}} at seed 26.
- d_B x per-cluster has the lower mean stream AUC and flags more benign graphs at every seed (seed-averaged, as run:
  {{sa:leads|leads-cluster:isgad-dB|leads-cluster:auc_stream}} and {{sa:leads|leads-cluster:isgad-dB|leads-cluster:benign_ever}}; equal reference sets:
  {{sa:leads-eqref|leads-cluster:isgad-dB|leads-cluster:auc_stream}} and {{sa:leads-eqref|leads-cluster:isgad-dB|leads-cluster:benign_ever}}).
- d_B+ x kNN against LEADS x per-cluster: the mean stream AUC is lower at every seed while the settings split (as
  run {{ps:leads|leads-cluster:isgad-dBplus|knn-k1:auc_stream:23}} at seed 23, {{ps:leads|leads-cluster:isgad-dBplus|knn-k1:auc_stream:27}} at seed 27; equal reference sets, seed-averaged
  {{sa:leads-eqref|leads-cluster:isgad-dBplus|knn-k1:auc_stream}}): a tie. It flags fewer benign graphs
  ({{sa:leads-eqref|leads-cluster:isgad-dBplus|knn-k1:benign_ever}} with equal reference sets) and misses attacks at every seed
  (attacks flagged {{s:isgad-dBplus|knn-k1:attacks_detected}}).
- ISGAD's detectors on LEADS's vectors flag fewer benign graphs at every seed (seed-averaged as run: LOF
  {{sa:leads|leads-cluster:leads|lof-k5:benign_ever}}, kNN {{sa:leads|leads-cluster:leads|knn-k1:benign_ever}}; equal reference sets: LOF
  {{sa:leads-eqref|leads-cluster:leads-eqref|lof-k5:benign_ever}}, kNN {{sa:leads-eqref|leads-cluster:leads-eqref|knn-k1:benign_ever}}). LOF also has the higher
  stream AUC at every seed as run ({{sa:leads|leads-cluster:leads|lof-k5:auc_stream}}); with equal reference sets the gain is smaller
  ({{sa:leads-eqref|leads-cluster:leads-eqref|lof-k5:auc_stream}}), and at seed 27 the mean is lower
  ({{ps:leads-eqref|leads-cluster:leads-eqref|lof-k5:auc_stream:27}}: one setting collapses while the other 11 improve).

## 9. Mimicry and dilution

Details in `mimicry/MIMICRY.md` (predictions written before the runs, negative controls of the same composition,
graph 574 kept out of every training, prototype, reference and test set).

- NDSS evasion graphs (graph 574 followed by a drive-by graph): LEADS flags
  {{j:mim:A/leads-sw-cluster/evasion/detected_attack_states:.2f}} of them on a state with attack edges; every ISGAD detector flags
  {{j:mim:A/isgad-dB-knn1/evasion/detected_attack_states:.2f}}, but it also flags {{j:mim:A/isgad-dB-knn1/control_574_benign/detected_attack_states:.2f}} of the controls where a benign
  tail replaces the attack. ISGAD reacts to the composition and the size, not to the attack.
- Dilution (attack preceded by k x |attack| benign edges): at k = 1, LEADS stage-wise flags
  {{j:mim:B/leads-sw-cluster/before|1.0|all/detected_attack_states:.2f}} of the attacks and {{j:mim:B/leads-sw-cluster/control|1.0/detected_attack_states:.2f}} of the matched controls, ISGAD d_B kNN
  {{j:mim:B/isgad-dB-knn1/before|1.0|all/detected_attack_states:.2f}} and {{j:mim:B/isgad-dB-knn1/control|1.0/detected_attack_states:.2f}}. Only at k = 0 is detection specific to the attack, for both.
- LEADS ranks the padded attacks above the controls better on complete graphs (AUC at k = 1:
  {{j:mim:B/leads-original/before_vs_control|1.0/auc_complete:.3f}} against {{j:mim:B/isgad-dB-knn1/before_vs_control|1.0/auc_complete:.3f}} for ISGAD d_B kNN); ISGAD's stage-wise detectors have
  lower benign FPR on that protocol (d_B+ kNN {{j:mim:A/isgad-dBplus-knn1/benign/fpr_any_state:.2f}} against
  {{j:mim:A/leads-sw-cluster/benign/fpr_any_state:.2f}} for LEADS, 25 benign graphs).
- d_B+ is monotone in the data: {{j:mim:isgad/dBplus_monotonicity/test_graphs_with_a_decrease_of_some_d_B+}} of {{j:mim:isgad/dBplus_monotonicity/test_graphs:,}} trajectories decrease, {{j:mim:isgad/dBplus_monotonicity/padded_graphs_below_their_attack_alone}} of
  {{j:mim:isgad/dBplus_monotonicity/padded_graphs:,}} padded graphs score below their attack alone. But the attacks alone score below every
  benign graph (raw min d_B+ median {{j:mim:isgad/raw_min_summary/driveby/median:,.0f}} for drive-by, {{j:mim:isgad/raw_min_summary/java_sampled/median:.2f}} for Java, threshold
  {{j:mim:isgad/raw_min_summary/threshold:,.0f}}), so raw d_B+ with a fixed threshold flags {{j:mim:B/isgad-dBplus-raw-min-fixed/before|0.0|all/detected_attack_states:.2f}} of the
  attacks at every k.

## 10. Cost

From `COST.md` (one core, the same per-edge work on both sides, LEADS measured on its own unmodified objects, setting
ALL tau 75 %, 14 graphs). The CPU table of `HEAD2HEAD.md` is indicative only: its LEADS figure includes file parsing
and its ISGAD figure only `StreamGED.add_edges`, on a shared machine.

- Throughput: LEADS {{c:cost_leads_eps}} edges/s, ISGAD d_B {{c:cost_isgad_eps}} edges/s, d_B+ {{c:cost_isgadp_eps}} edges/s (m = 10): ISGAD is
  {{c:cost_dB_m10}} x slower for d_B ({{c:cost_dB_m10_pergraph}} x per graph) and {{c:cost_dBplus_m10}} x for d_B+; linear in m
  ({{c:cost_dB_m5}} x at m = 5, {{c:cost_dB_m20}} x at m = 20).
- Memory per graph: {{c:cost_isgad_mem_mb}} MiB for ISGAD (m = 10) against {{c:cost_leads_mem_mb}} MiB for LEADS ({{c:cost_mem_ratio}} x).
- Incrementality buys no throughput on this protocol: recomputing d_B / d_B+ from scratch at LEADS's stages costs
  {{c:cost_scratch_ratio}} x the incremental engine run over every edge. Every metric here is evaluated at grid stages,
  so the per-edge exactness that ISGAD pays for is used by none of them.

## 11. What the paper can claim / cannot claim

**Can claim** (with the numbers above):

1. ISGAD maintains d_B / d_B+ exactly, edge by edge (the values equal recomputation at every stage; COST.md), at
   {{c:cost_isgad_eps}} edges/s per core for d_B with m = 10.
2. Conditioning detection on the stage of a growing graph removes the false positives of a detector trained on
   complete graphs: against the published LEADS detector, every ISGAD cell lowers the FPR before the first complete
   attack from {{m:LEADS-ref|original:fpr_pre}} to {{m:isgad-dBplus|knn-k1:fpr_pre}}-{{m:isgad-dB|leads-oof:fpr_pre}} and benign graphs ever flagged from {{m:LEADS-ref|original:benign_ever}} to
   {{m:isgad-dB|knn-k1:benign_ever}}-{{m:isgad-dB|leads-cluster:benign_ever}}, and raises the AUC before completion from {{m:LEADS-ref|original:auc_pre}} to
   {{m:isgad-dBplus|lof-k5:auc_pre}}-{{m:isgad-dB|leads-cluster:auc_pre}} (12 of 12 settings each). This must be stated together with the fact that LEADS's own
   stage-wise mode gets the same gain, with better numbers.
3. Stage-wise LOF / kNN detectors with out-of-fold quantile thresholds, run on LEADS's vectors, flag fewer benign
   graphs than LEADS's per-cluster thresholds: kNN {{m:leads|knn-k1:benign_ever}} against {{m:leads|leads-cluster:benign_ever}}
   ({{w:leads|leads-cluster:leads|knn-k1:benign_ever}}; equal reference sets {{w:leads-eqref|leads-cluster:leads-eqref|knn-k1:benign_ever}}), at every seed, still flagging every attack graph
   as run (attacks flagged {{s:leads|knn-k1:attacks_detected}} over the seeds; {{s:leads-eqref|knn-k1:attacks_detected}} with equal reference sets).
   This is a detector result at another operating point, not a result about the GED representation.
4. d_B+ is monotone under supergraphs in the data (0 violations), and this does not give robustness to mimicry or
   dilution on StreamSpot: the negative result is shared with LEADS.
5. The cost: two orders of magnitude more CPU per edge than LEADS and {{c:cost_mem_ratio}} x its memory.

**Cannot claim:**

1. That ISGAD's representation beats LEADS's on StreamSpot. With the same detector and the same reference graphs,
   the mean prefix AUC and the complete-graph AUC of every ISGAD cell are below LEADS's; the stream AUC is higher on
   average in 3 of 8 cells (both representations under LEADS's OOF thresholds, whose LEADS cell collapses on YDC, and
   d_B+ x kNN), never in more than 8 settings of 12, and those cells flag fewer of the attack graphs
   ({{m:isgad-dB|leads-oof:attacks_detected}}, {{m:isgad-dBplus|leads-oof:attacks_detected}} and {{m:isgad-dBplus|knn-k1:attacks_detected}} against {{m:leads-eqref|leads-oof:attacks_detected}} and {{m:leads-eqref|knn-k1:attacks_detected}}).
2. Earlier detection: per family, no ISGAD cell is earlier than LEADS in any setting.
3. A better mid-stream ranking: the AUC@9.7k gain is one stage; the mean prefix AUC is lower.
4. A lower false-positive rate before completion than LEADS's stage-wise detector: d_B's is higher at every seed
   ({{sa:leads|leads-cluster:isgad-dB|leads-cluster:fpr_pre}} seed-averaged); d_B+ x kNN ties.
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
