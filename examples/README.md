# Example logs and batch results

Real runs with `gemini-3.5-flash-lite` on 2026-12-03, copied from `runs/`. The only edit:
absolute paths to the original machine were replaced by `runs/`.

View any log as readable steps:

```bash
./resolve show examples/logs/c19-einstein-translated-074251950297.jsonl
```

## Logs

| File | What it shows |
|---|---|
| `c08-bert-abbrev-074149096492.jsonl` | a normal run: parsed, one Crossref search, accepted by code |
| `c19-einstein-translated-061819644261.jsonl` | **bug, before:** the right record is found in all 4 searches and dropped each time (`title similarity 0.47`), even when the search used its German title |
| `c19-einstein-translated-074251950297.jsonl` | **bug, after:** the rewrite replaces the title check; the record is kept as a relaxed match, confirmed by the model, and the output states the difference |
| `c25-higgs-cms-arxiv-id-062018602069.jsonl` | **feature, before:** the arXiv ID in the input is never used; 3 rewrites, 9 model calls, 53 s, "can't tell" |
| `c25-higgs-cms-arxiv-id-074443530002.jsonl` | **feature, after:** the arXiv ID is fetched directly, its DOI is followed into Crossref, the journal version is returned in about 3 s |
| `c17-alexnet-year-trap-074248183216.jsonl` | **open finding:** the right record (2017) is dropped by the year check in every search; the rewrite prompt never says why records were dropped, so the model never relaxes the year |

The c19 and c25 "before" logs come from the first batch, which predates the per-input plan,
so they show the general plan instead.

## Batches

| File | Score on `cases/test_set.jsonl` |
|---|---|
| `batches/baselineA-20261203T044325Z.jsonl` | 9 / 28 (Crossref top hit, no model) |
| `batches/baselineB-20261203T044355Z.jsonl` | 15 / 28 (top hit plus the code filter, no model) |
| `batches/agent-before-20261203T061703Z.jsonl` | 23 / 28 (agent before the Phase 2 changes) |
| `batches/agent-after-20261203T074139Z.jsonl` | 27 / 28 (agent after the Phase 2 bug fix and feature) |

```bash
./resolve score examples/batches/agent-after-20261203T074139Z.jsonl
```
