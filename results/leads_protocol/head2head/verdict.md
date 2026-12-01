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
