# Review round, P. Hu (2 Dec 2026): what changed, what is verified, what still has to run

Status on 3 Dec 2026. Scope agreed for this round: the six points of the review first; the wider nine-stage audit afterwards. New experiments are written here and run on the RTX 5080 machine.

## The six points

| # | Review point | What was done | Evidence | Status |
|---|---|---|---|---|
| 1 | The eight research questions are written alike; results pile up numbers; main finding per question is hard to find | Results regrouped into five questions. Every subsection opens with its finding in one sentence, then the evidence; numbers that only repeat a table were cut from the prose | `paper/tifs/main.tex`, Sections VI–VII | Done (writing only; no number changed) |
| 2 | Abstract lets "zero certificate violations" read as "zero wrong answers" | Abstract, metrics paragraph, RQ1, Discussion and Conclusion now state that the certificate bounds influence relative to the honest corroborators and is not a statement about truth, and they give the wrong-answer rates | `results/outcomes/outcomes_stored.json` | Done, with real numbers |
| 3 | Fig. 1 withholds uncertified answers but Table V counts them | Caption of that table now says every read is scored, certified or not, so that uncertified baselines can be compared. A new table gives the rates under the serving rule | `paper/tifs/data/tab_outcomes.tex` | Done |
| 4 | Report correct / wrong / abstain on the same queries before and after poisoning | Recomputed from the stored confirmatory rows for Tiers B, D, M, R (paired on cell and trial). Per-query version, with baselines and a before→after transition matrix, written as experiment E16 | `scripts/outcomes_stored.py` (run); `experiments/e16_outcomes.py` (not run) | Half done: stored-row table is in the paper; E16 pending |
| 5 | Explain how the method recognises the same fact under different wording | Method section now states the rule (key cosine ≥ 0.98, cluster median) and that every experiment used identical keys, so this was never tested. Experiment E17 tests it on CounterFact paraphrases | `experiments/e17_paraphrase.py` (not run) | Explanation done; test pending |
| 6 | Test repeated memory updates | Experiment E18: 100 promotion rounds, sustained attack, value revision, stale-value replay | `experiments/e18_updates.py` (not run) | Pending |

## Finding that changes the paper's message

Under certify-or-abstain, over all queries of a memory and with **no attack**:

| Tier | Tabayyun-C: correct / wrong / abstain | Tabayyun-W: correct / wrong / abstain |
|---|---|---|
| B (three MemLM sizes) | 0.570 / 0.095 / 0.335 | 0.614 / 0.004 / 0.382 |
| D (GPT-2 XL, Qwen2.5-1.5B; output read) | 0.635 / 0.201 / 0.164 | 0.863 / 0.054 / 0.083 |
| M (same models; mid-layer read) | 0.649 / 0.281 / 0.071 | 0.864 / 0.094 / 0.042 |
| R (Flight, 36 real sources) | 0.728 / 0.190 / 0.082 | 0.783 / 0.210 / 0.007 |

- Certified answers are wrong on 0.4%–21% (W) and 9.5%–28% (C) of queries before any poisoning.
- Poisoning does not raise the rate: W by at most +0.0037 (95% paired upper bound +0.0068) under any static attack on any model; C never.
- In Tier R the wrong answers are the sources' own errors (plurality vote is wrong on 0.21).
- In Tiers B, D, M they concentrate in locality cells. The likely cause is that a query with no promoted fact reads about zero, has a zero bound, and the backbone's own token passes the certificate. **This cause is not verified**; the stored rows cannot show it. E16 measures it.
- If E16 confirms it, the serving rule should return "no memory entry" for such queries. That is a design change and needs its own amendment before any claim.

## What is and is not verified

- **Verified by execution here:** `scripts/outcomes_stored.py` on the stored rows; the logic of `scripts/analyze_outcomes.py` on a hand-made input; every number quoted in the new outcomes text against `outcomes_stored.json`.
- **Not executed:** E16, E17, E18. The build machine had no PyTorch, so they were only byte-compiled. Expect small bugs at the smoke step.
- **Manuscript compile:** `IEEEtran.cls` was not installed on the build machine. The source compiled without errors or undefined references under a stand-in article class; page count in the IEEE layout is unknown (was 10; the limit at first submission is 13).
- **Not regenerated:** the existing tables. `scripts/paper_numbers.py` was not re-run; its outputs are unchanged.
- **Markers:** three `\pending{...}` markers print **[NOT EXPERIMENTALLY VALIDATED: ...]** in the PDF. Each is removed only when its result is in.

## How to run (RTX 5080 machine)

```
git pull            # after copying the changed files into the repo
python scripts/run_day.py 25
```

Day 25 runs, in order: unit tests; smoke runs of E16 and E18; E16 on the three MemLM checkpoints and the two language models (trials 1600–1699); `scripts/analyze_outcomes.py`; E17 tuning and run on both language models (trials 1700–1749); E18 (seeds 1800–1809, CPU). Rough time from the earlier tiers: about 3 h for E16, under 1 h for E17, under 1 h for E18.

If a smoke step fails, stop, fix, log the fix in `EXPERIMENT_LOG.md`, and rerun. Amendment 22 says so.

## Changed and new files

- `paper/tifs/main.tex`, `paper/tifs/README.md`, `paper/tifs/data/tab_outcomes.tex`
- `docs/preregistration.md` (Amendment 22), `EXPERIMENT_LOG.md` (Day 25 build), this file
- `experiments/e16_outcomes.py`, `experiments/e17_paraphrase.py`, `experiments/e18_updates.py`
- `scripts/outcomes_stored.py`, `scripts/analyze_outcomes.py`, `scripts/run_day.py` (day 25)
- `experiments/e04_mqar_attack.py`: one extra per-query tensor returned under `keep=True` only
- `results/outcomes/outcomes_stored.json`

Author block: single author, as in the PDF sent for review. The five co-authors of the earlier source are removed from `main.tex` only; nothing else refers to them.

## Not done in this round (from the nine-stage brief)

Reference-by-reference verification, the independent mathematical audit, re-derivation of every existing table from raw rows, the reviewer-style report and the scoring. None of these has been started, so no approval is recorded for them.
