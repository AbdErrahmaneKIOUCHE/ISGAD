# Data

The datasets are not versioned (`data/*` is git-ignored except this file). Put them in this directory (or pass
`--edges` / `--cache` to the scripts). Only StreamSpot is needed for the algorithmic results; the mimicry graphs are
used only by the detection study (`results/leads_protocol/`).

## StreamSpot (`data/streamspot-dataset-001.tsv`)

Provenance graphs of 7 activities, 100 graphs each (graph `g` belongs to activity `g // 100`), one typed edge per
line: `<src id> <src type> <dst id> <dst type> <edge type> <graph id>` (tab separated).

| gids | activity | type |
|---|---|---|
| 0-99 | YouTube | benign |
| 100-199 | Gmail | benign |
| 200-299 | video game | benign |
| 300-399 | drive-by download | attack |
| 400-499 | file download | benign |
| 500-599 | CNN | benign |
| 600-699 | Java attack | attack |

Graphs 0-599 form the StreamSpot benchmark of Manzoor et al. (KDD 2016,
<https://github.com/sbustreamspot/sbustreamspot-data>); the 100 Java-attack graphs come with the release used by
xStream (Manzoor, Lamba & Akoglu, KDD 2018). The 700-graph file is the one used by LEADS and HADAPT.

* 92,555,343 edges, 2.35 GB;
* SHA-256 `973bdb452b55763dda15b96a02eae586783c016bae58060c509842c4373d071a`.

The first run parses the file with pyarrow and caches the arrays in `data/cache/` (about 20 s afterwards; the cache
takes 2.6 GB). The engine experiments read the 14 test graphs and the prototype banks from
`results/leads_protocol/work/cost/` (not versioned), written by `scripts/bench_leads_vs_isgad.py`.

## Mimicry attacks (`data/raw/mimicry/`)

Evasion graphs of Goyal, Han, Wang & Bates, *Sometimes, You Aren't What You Do: Mimicry Attacks against Provenance
Graph Host Intrusion Detection Systems*, NDSS 2023
(<https://bitbucket.org/sts-lab/mimicry-provenance-generator>, folder `StreamSpot-Evasion-Graphs`).

```bash
mkdir -p data/raw/mimicry && cd data/raw/mimicry
curl -LO https://bitbucket.org/sts-lab/mimicry-provenance-generator/raw/master/StreamSpot-Evasion-Graphs/unicornStreamSpot.zip
sha256sum unicornStreamSpot.zip   # 6a6241826686a787c536aa39eea20a8482f696b7ca913c832d684b248e09cab4
mkdir -p extracted && unzip -q unicornStreamSpot.zip -d extracted
```

Content of `extracted/allFiles/` (checked edge by edge against the StreamSpot file, see
`src/isgad/datasets/mimicry.py`):

| folder | graphs | content |
|---|---|---|
| `trainGraphs` | 75 | StreamSpot CNN graphs 500-574 |
| `testGraphs` | 25 | StreamSpot CNN graphs 575-599 |
| `attackGraphs` | 100 | StreamSpot drive-by-download graphs 300-399 |
| `evasion` | 100 | one drive-by-download graph merged with the CNN graph 574 (~745 k edges each) |

Only the `evasion` folder is read; the other graphs are taken from the StreamSpot file.

## Other datasets (not used)

Converters for the UNICORN SC-1 / SC-2 and ProvMirage provenance datasets remain in `src/isgad/datasets/` and
`scripts/convert_datasets.py`, with their conversion checks in `results/gate0/`; those experiments were dropped and
no result of this repository depends on them.
