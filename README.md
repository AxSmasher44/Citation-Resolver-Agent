# Citation resolver agent

Given a messy citation string (it may mix a topic phrase with citation fragments), the agent
returns the identifier of the cited paper (a DOI from Crossref or an arXiv ID from arXiv) with
its title, authors and year as recorded by that source, or says it can't tell.

On 28 verified test inputs it resolves 27 correctly (script-only baselines: 9 and 15).

## Run it: 3 commands

Needs Python 3.11 or newer, macOS or Linux (Windows: see below).

```bash
./setup.sh
./resolve "transformer models with attention mechanisms, attention is all you need vasvani"
./resolve --batch cases/test_set.jsonl
```

1. `./setup.sh` creates `.venv`, installs the pinned packages and runs the 81 offline tests
   (no network or key needed).
2. The first `./resolve` asks for the Gemini API key once (typing is hidden). It is saved to
   `.secrets/gemini_api_key`, readable only by you and ignored by git, and reused on later runs.
   A `GEMINI_API_KEY` environment variable, if set, takes precedence.
3. `--batch` runs all 28 test cases (about 10 minutes, mostly rate-limit waits) and prints the
   command that scores them.

The model (`gemini-3.5-flash-lite`) and its free-tier rate limits are fixed in `config.toml`.

## Other commands

```bash
./resolve --check                                  # model, and where the API key will come from (never shown)
./resolve --reset-key                              # forget the saved key and enter it again
./resolve show --latest                            # the last run's log as readable steps
./resolve show --list                              # recent runs with input and result
./resolve show c19                                 # a batch case's log, by case id
./resolve score runs/batch-agent-<time>/results.jsonl   # score a batch against cases/test_set.jsonl
./resolve --before bugfix "..."                    # run with the Phase 2 bug fix switched off
./resolve --before feature "..."                   # run with the Phase 2 feature switched off
./resolve --baseline B --batch cases/test_set.jsonl     # script-only baseline, no model
```

## Example output

```
Found: DOI 10.18653/v1/n19-1423
  BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding
  Devlin, Chang, Lee, Toutanova (2019)
  Proceedings article, from Crossref
  https://doi.org/10.18653/v1/n19-1423
  Run: 3.1 s, 327 tokens
  Full log: python -m resolver.show <run id>
```

## How it works

```
parse (model) -> search Crossref -> filter -> dedupe -> route -> decide (model, unclear cases only)
  -> verify -> if unresolved: rewritten search (model proposes, at most 3 per run) -> arXiv fallback -> output
```

- The model does three jobs: parse the input, choose between close candidates, propose rewritten
  searches. Code does everything else.
- The model returns a number from the candidate list, never an identifier, so it can't invent a DOI.
  Every field in the answer is copied from the source record.
- Published versions beat preprints. Among duplicates the newest record wins, and the output names
  the others.
- Every run writes `runs/<run id>.jsonl`: the input, the plan for that input, each tool call with its
  input and output, every filter decision with its reason, each model prompt and response, waits,
  retries, the final output, time and tokens. Logs stay on your machine (git-ignored).

### Phase 2 changes (found from the logs)

- **Bug fix:** a rewritten search can now relax or replace one of the checks (year, first author, title),
  within code-enforced limits, and the output says exactly how the answer differs from the input.
  Before, a rewrite changed the search but results were still judged against the original input, so
  the right record could be found and then dropped (e.g. Einstein's paper, stored under its German title).
- **Feature:** published-version lookup through arXiv: fetch arXiv IDs given in the input, search arXiv
  by title when an author search finds nothing (collaboration papers), and follow arXiv's link to the
  journal DOI.

`examples/` holds real logs and batch results from these runs; see `examples/README.md`.

## Windows

```powershell
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m resolver "transformer models with attention mechanisms, attention is all you need vasvani"
```

Use `.venv\Scripts\python -m resolver.show --latest` in place of `./resolve show --latest`.
Windows support is untested.

## Layout

| Path | What |
|---|---|
| `config.toml` | all settings: model and limits, thresholds, Phase 2 switches |
| `resolver/agent.py` | one run from start to finish: the loop, rewrite budget, arXiv fallback |
| `resolver/parse.py`, `decide.py` | model steps (parse, decide, rewrite) and code steps (route, verify) |
| `resolver/filters.py`, `dedupe.py`, `records.py` | deterministic matching, scoring, duplicate grouping |
| `resolver/relax.py`, `published.py` | Phase 2 bug fix and feature |
| `resolver/sources/` | Crossref and arXiv clients |
| `resolver/model.py`, `apikey.py` | Gemini client (JSON output) and API key handling |
| `resolver/ratelimit.py`, `backoff.py` | shared rate limiter, 429/5xx backoff |
| `resolver/runlog.py`, `show.py`, `present.py` | run logs, the log viewer, the readable answer |
| `resolver/runner.py`, `score.py`, `baselines.py` | batch runs, scoring, script-only baselines |
| `cases/test_set.jsonl` | 28 test cases in 13 categories, expected answers checked live |
| `tests/` | offline tests on real API responses saved in `tests/fixtures/` |
| `examples/` | real run logs and batch results |
