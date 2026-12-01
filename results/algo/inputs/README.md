# Inputs of the engine experiments

`cost/` is a copy of the prototype banks (`bank_m5.npz`, `bank_m10.npz`, `bank_m20.npz`: branch classes of the
5, 10 and 20 prototype graphs, `isgad.engine.PrototypeBank` fields) and of the selection of the 14 test graphs
(`setup.json`, `gids.txt`) used by `scripts/bench_baselines.py`, `scripts/usecase_monitoring.py`,
`scripts/bench_revision.py` and `scripts/bench_engine_memory.py`. Those scripts read them from
`results/leads_protocol/work/cost/` (not versioned), where `scripts/bench_leads_vs_isgad.py` writes them together with
the edge arrays of the 14 graphs (`graphs/g<gid>.npz`, cut from `data/streamspot-dataset-001.tsv`). To rerun the
experiments without the LEADS run that selected the prototypes, copy these files back to
`results/leads_protocol/work/cost/` and write the graphs with `isgad.data.load_edges` (`src`, `src_type`, `dst`,
`dst_type`, `e_type` of every gid of `setup.json`). `SHA256SUMS` lists the checksums.
