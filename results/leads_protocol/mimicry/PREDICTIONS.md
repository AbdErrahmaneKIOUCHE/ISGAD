# Mimicry / dilution: predictions written before any measurement

Written on 2026-11-30 before any run of `scripts/run_mimicry_leads.py` (no score, decision or threshold of the new
protocol had been computed). Kept unchanged; MIMICRY.md compares them with the measurements.

## Reasoning

* LEADS: `e_j = sum_v deg(v) / (2|E|) sim(LS_v, p_j)` is a degree-weighted *average*. Padding an attack A with
  k |A| benign edges moves the embedding to about `(E_A + k E_B) / (1 + k)`: the excess distance of the attack to
  the benign clusters is divided by about 1 + k.
* ISGAD d_B features (`both` = normalised d_B and size residuals) are divided by the size of the graph as well:
  the same dilution is expected, maybe slower (the cost of the unmatched attack branches is additive).
* d_B+ (one-sided) is monotone under supergraphs (docs/method.md, Prop. 5): any padding keeps
  `min_j d_B+(A + padding, P_j) >= min_j d_B+(A, P_j)`. With one fixed threshold and a sticky alarm, the detection
  of raw d_B+ can only grow with k, and it is the same in both layouts (same complete graph, and every prefix is a
  subgraph of it). The stage-wise LOF / kNN on the log d_B+ features compare with benign references of the same
  size, whose d_B+ also grows with size: no guarantee there.
* AFTER layout: the first |A| edges are the attack alone, so any sticky stage-wise detector that catches A before
  its end catches every padded version as well; only the complete-graph decisions are diluted.

## Predictions

Part A (train CNN 500-573, test CNN 575-599 + 100 evasion graphs; 574 nowhere in training):

1. LEADS original (complete graphs): <= 10 % of the evasion graphs flagged; drive-by control ~100 %.
2. LEADS stage-wise (cluster / oof): the attack part is only seen at the last grid stage(s) of an evasion graph;
   <= 10 % flagged on a state that contains attack edges.
3. ISGAD d_B (`both`, LOF k=5 / kNN k=1): <= 20 % flagged on a state that contains attack edges; alarms possible on
   the benign 574 prefix (574 is larger than every training graph), i.e. for the wrong reason.
4. ISGAD raw min_j d_B+, fixed threshold (max over the non-prototype training graphs), sticky: if the drive-by
   graphs alone exceed the threshold (expected: their branches are not contained in CNN graphs), 100 % of the
   evasion graphs are flagged; but 574 alone probably exceeds the threshold too (its size), so the flag is not
   attributable to the attack in Part A. FPR on the 25 benign test graphs: 5-30 % (d_B+ grows with size).

Part B (50 drive-by + 50 Java attacks, padding k = 0, 0.5, 1, 2, 4, 8 x |A| from held-out CNN graphs):

5. LEADS original (complete graphs): ~100 % at k = 0, <= 50 % at k = 2, ~0 % at k >= 4; identical in both layouts.
6. LEADS stage-wise: AFTER ~ the k = 0 rate for every k; BEFORE decreasing with k, below 50 % at k >= 4.
7. ISGAD d_B (`both`, LOF / kNN): AFTER ~ k = 0 rate; BEFORE decreasing with k, maybe slower than LEADS.
8. ISGAD d_B+ (`plus`, LOF / kNN): BEFORE decreasing with k, slower than d_B (log of raw values, no size
   normalisation).
9. ISGAD raw min_j d_B+ (fixed threshold, sticky): non-decreasing in k in both layouts (theorem); 100 % at every k
   if the attacks alone exceed the threshold; the price is its FPR on benign graphs (prediction 4), and at large k
   the padding alone may already exceed the threshold (control reported).
