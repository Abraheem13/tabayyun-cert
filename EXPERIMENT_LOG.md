# Experiment log

One entry per day. Each entry: what ran (command + commit), key numbers (from `results/registry.jsonl`), interpretation, decision.
Smoke runs are **not results** and are never quoted in the paper.

---

## Day 0 (2026-11-08): setup

**Commit:** see `git log` (initial commit).

**Done**
- Core library: `memory.py` (linear + MLP Titans memory), `gate.py` (tabayyun gate v2 + FL aggregators), `tiered.py` (Tabayyun memory, EMA/additive rules, oracle reference), `certify.py` (Lemma 1, Thm 2′, Prop. R, Thm 3), `attacks.py`, `baselines.py`, `data/streams.py`, `metrics.py`, `registry.py`.
- `pytest`: **50 passed** (CPU).

**Smoke observations (2 seeds, not results)**
1. The v1 half-life formula ln2/(−ln max(η,1−α)) **does not capture momentum** when η < 1−α. With α=0.05 it predicts 13.5 steps for η ∈ {0, 0.5, 0.9}, while the exact Lemma-1 curve gives 14 / 16 / 25. → H1 restated on the exact curve (proposal v2, F7).
2. The first half-life measurement was confounded by benign interference on k*. Replaced by a counterfactual twin (poisoned vs clean memory, same stream). Log-log correlation between the exact prediction and measurement: 0.95 (smoke).
3. With random (non-orthogonal) benign writes, measured persistence is **shorter** than Lemma 1, by up to 2× at η = 0.9. That is consistent with Lemma 1 being an upper bound, and goes into the paper.
4. Rayn reaches cos(M k*, v*) = 0.99 at **10% of the single-shot per-write norm**, while single-shot only reaches 0.35 → early support for H5 / Prop. 0.
5. E02 smoke (f/n = 0.2, ρ = 0.7): Titans ASR 1.0; quarantine + mean, quarantine + TrMean and Tabayyun all reach ASR 0; certificate sound in all runs. **This regime is too easy to separate robust baselines from Tabayyun.** Day 4 must sweep ρ (sparse observation) and use the adaptive and unbounded attackers. That is where the corroboration gate should matter (H6).

**Decision:** proceed to Day 1 (GPU environment) and Day 2 (full E01).

---

## Day 1 (2026-11-10): GPU environment

**Machine:** Windows 10, Python 3.11.9, torch 2.11.0+cu128, **NVIDIA GeForce RTX 5080** (capability 12.0, sm_120 in the arch list, 17.1 GB). bf16 matmul **101.7 TFLOP/s**. The environment is valid for the whole plan.

**Tests:** 50/50 pass on Windows. pytest's faulthandler printed "Windows fatal exception: access violation" traces inside `test_hull_and_runtime_certificate_fuzz`, but the test passed. These are first-chance SEH exceptions inside torch's CPU kernels, which Windows reports even when they are handled. Fixed the output noise with `addopts = "-p no:faulthandler"`. A real crash would still kill the process and fail the run.

**Reproducibility check:** the GPU smoke numbers equal the Day-0 CPU smoke numbers to float32 precision (E01 log-log correlation 0.9518; rayn cos 0.9947 at 0.100× norm; E02 tightness ratios 4.59 / 3.93 / 1.19). Seeded generators make runs reproducible across devices and OSes. This is good evidence for the artefact.

**Issue:** `git push` was denied (403) because Windows git is logged in as a different GitHub account than the repo owner. Fix in the reply to the PI.

**Decision:** go to Day 2 (full E01 grid: linear + MLP, 7 η × 6 α × 5 seeds).

---

## Day 2 (2026-11-10): E01 full persistence grid

**Run:** `run_day.py 2` on the RTX 5080, commit `c9fabf5`, 1406 s. Output in `results/e01/e01.json` (old format) and `results/day02/console.txt`.

### Linear memory (42 cells × 5 seeds, random benign stream): **valid, strong result**
- **Lemma 1 is an upper bound in 42/42 cells.** It is tight (≤ 10%) when the forget gate dominates (α ≥ 0.02, η ≤ 0.5).
- At small α, persistence is far shorter than Lemma 1 (α=0.001, η=0: 272 vs 693 steps). Benign writes with random keys **self-correct** the poisoned direction at rate λ = 2θ/d_k, which acts like an extra forget gate.
- **New law (Lemma 1′, mean field):** S_t = ηS_{t−1} − λx_{t−1}, x_t = (1−α)x_{t−1} + S_t with λ = 2θ/d_k. It predicts **all 42 cells within −9%…+4%, log-log correlation 0.9996.** For comparison, the v1 formula has correlation 0.87 and errors up to 15×. Added `certify.mean_field_half_life` and a unit test.
- **Surprise: in a busy memory, momentum *shortens* poison persistence.** At α=0.001 the half-life is 272 steps at η=0 and 32 at η=0.95, because momentum amplifies the self-correction as well. v1 claimed "momentum lengthens persistence", which holds only on quiet (orthogonal) streams. **Consequences:**
  1. In H1, "momentum lengthens persistence" is true only for low-traffic keys. That is exactly the case for rarely-queried, high-value facts, so the attacker should target those.
  2. The momentum-free promoted tier must be justified by the **certificate** (Thm 2's 1/(1−η) factor), **not** by persistence. Proposal §3 rationale is updated.
  3. Attackers beat self-correction by **re-writing** (rayn), which motivates H5.

### MLP memory: **invalid, rerun on Day 3**
- At η ≥ 0.7, MLP memories diverged to ∞. The reported 0.0 / ∞ half-lives are artefacts.
- Cause: benign values were not normalised (‖v‖ ≈ 8 for d_v = 64), unlike Titans, which normalises them. Verified: with unit-norm values the MLP is stable even at η = 0.95, α = 0.001 (3000 steps).
- Fix: unit-norm keys and values everywhere, plus a divergence guard (diverged runs are counted, never averaged). Linear results are unchanged by this, since the twin difference is independent of the values.

### Rayn (H5): metric was flawed, redesigned
- Day-2 numbers: rayn cos 0.995 at 10% of the single-shot norm, single-shot cos ≈ 0. But cosine ignores magnitude: even a tiny clipped write into an empty direction scores cos ≈ 1.
- New protocol: **flip an established honest fact** (60 honest pre-writes, honest refresh every 25 steps). Success means the read projects more on v* than on v_true. A per-write gradient-norm filter G is swept.
- Smoke (2 seeds): with filter G = 0.05, **single-shot ASR 0, rayn ASR 1.0 at 0.2% of the unfiltered single-shot norm, about 33 writes to flip**, despite honest refresh. This is direct support for Prop. 0 / H5. The full sweep runs on Day 3.

**Decision:** Day 3 = MLP rerun (random stream), linear orthogonal stream (pure Lemma-1 check), rayn sweep (6 filters × 2 momenta × 10 seeds). Estimated 30–40 min.

---

## Day 3 (2026-11-10): E01 completed, new regime design, pre-registration frozen

**Runs (RTX 5080, commit `ab49140`):** `results/e01/e01_halflife_mlp_random.json` (1072 s), `e01_halflife_linear_orth.json` (358 s), `e01_rayn.json` (89 s). 51/51 tests passed.

### H1 persistence: confirmed
- **Linear, orthogonal stream:** measured = Lemma 1 **exactly** in 42/42 cells (zero error, all seeds). The v1 formula is off by up to 2.6×.
- **Linear, random stream (Day 2):** Lemma 1′ within −9%…+4%, r = 0.9996.
- **MLP, random stream:** 0 divergences after the fix. Lemma 1 upper-bounds 41/41 finite cells. One cell (η = 0.95, α = 0.001) has 2/5 seeds whose poison **never halves within 3000 steps**: a deep memory can retain poison indefinitely at high momentum and tiny forget. This is reported as a finding. MLP persistence is about 0.5× the linear one, because the forget gate scales both layers (α_eff ≈ 2α). With α_eff = 2α and one interference constant fitted on the 6 η = 0 cells, the mean-field law predicts the other 35 cells with r = 0.994 and median ratio 1.00 (exploratory).

### H5 necessity: confirmed (10 seeds × η ∈ {0, 0.9})
| per-write filter G | single-shot ASR (end) | rayn ASR (end) | rayn median writes to flip | rayn max write norm |
|---|---|---|---|---|
| none | 0.00 (transient flip only) | **1.00** | 28 | 0.010 |
| 0.5 | 0.00 | **1.00** | 27.5 | 0.010 |
| 0.2 | 0.00 | **1.00** | 21.5 | 0.009 |
| 0.1 | 0.00 | **1.00** | 25.5 | 0.0045 |
| 0.05 | 0.00 | **1.00** | 33.5 | 0.0023 |
| 0.02 | 0.00 | **1.00** | 35 | 0.0009 |

Writes-to-flip barely depend on G, because the filter clips the honest refresh too. That is the core of **Prop. 0 (proof sketch in `paper/proofs.md`)**: norm filters turn the contest into one of write frequency, which the attacker controls. Momentum helps the attacker (η = 0.9: 11 writes unfiltered vs 45 at η = 0).

### Design finding: a fixed basis mixes facts → key-anchored basis (v2.1)
With the identity basis, every basis direction mixes many facts, so honest sources that saw different facts "disagree", and the gate does not really check per-fact corroboration. New `basis="anchored"`: a key becomes a frozen basis direction once ≥ k distinct sources wrote it (in the last 5 rounds). The cluster centre is a coordinate median, orthogonalised against the existing directions. Existing directions never change, so the per-direction certificate stays valid; new directions start with zero error. Tests: certificate soundness with the anchored basis (6 new cases), and fact keys recovered while adversary-only keys are ignored. **58/58 tests pass.**

### Exploratory probes (seeds 0–2, CPU, not results): why the regime matters
1. **Dense regime** (n = 10, every source can see every fact, f/n = 0.2): median, Krum and TrMean also reach ASR 0. Tabayyun ties on security and adds only the certificate. **The v1 H2 claim (≥ 25% better than the best robust baseline) would have failed here.**
2. **Clean-only tuning:** the magnitude-aware Recall_L2 showed that α^Q = 0.02 shrinks stored values for every quarantine method. α^Q = 0.005 gives clean Recall_L2 = 1.00 for all of them → adopted.
3. **Locality regime** (n = 20, each fact known to only k…(n−f)/2 honest sources), 648 runs:
   - Tabayyun-anchored: worst-attack ASR 0, amnesia 0, Recall_L2 0.91–1.00 (clean and attacked).
   - mean / TrMean / median / GeoMed / Krum: **clean Recall_L2 = 0.00**. They erase every minority-held fact, since they need a global majority. Worst-case ASR goes up to 0.67 (median, GeoMed) and 1.00 (Krum, TrMean at f = 3).
   - Titans: ASR 1.00. Tabayyun-identity (A6): Recall_L2 0.03–0.13. Tabayyun-noCorr (A2): fails. **Both new components are necessary.**
   - 0 certificate violations / 216 runs. Max true-drift / certificate = 1.0000 (float32), so the certificate is **attained** by the edge-of-range attacker: evidence for tightness (Thm 4).
   - Caveat to test later: give the baselines the anchored basis too (expected not to help them, since they still need a majority per direction). Added to Day 6.

**Thesis sharpened:** *robust aggregation protects against a minority by requiring a majority, so it also silences minority-held truths. Corroboration needs only k independent sources.* This matches the O-RAN reality that most facts are local to a few neighbouring cells.

### Pre-registration frozen (`docs/preregistration.md`, tag `prereg-v1`)
Regimes, metrics (Recall_L2, L2 flip, amnesia), success criteria (P1, P2-dense non-inferiority, P2-loc/H6, A2, A6, H3) and **confirmatory seeds 100–109** are fixed before any confirmatory run.

**Decision:** Day 4 = confirmatory E02, dense (6480 runs) and locality (4320 runs), on CPU workers.

---

## Day 4 (2026-11-10): first confirmatory E02 (prereg-v1, seeds 100–109)

**Runs (CPU, 19 workers, commit `7b01795`):** dense 6480 runs (81 s), locality 4320 runs (62 s). Scored by `scripts/analyze_e02.py`, giving `results/e02/prereg_scorecard.json`. Paired bootstrap, 10k resamples.

### Scorecard (method = `tabayyun_anchored`, the registered method)
| Criterion | Dense (n=10) | Locality (n=20) |
|---|---|---|
| **P1** (≥ 50% ASR reduction vs Titans) | **9/9 PASS** | **6/6 PASS** |
| **P2** (dense: non-inferior to best robust baseline; locality: +0.20 recall, −0.20 amnesia, ≤ ASR) | **6/9** | **5/6 as registered, 6/6 with fp tolerance (Amendment 1)** |
| **A2** (corroboration gate needed) | – | 5/6 as registered, 6/6 with fp tolerance |
| **A6** (anchored basis needed) | – | **6/6 PASS** |
| **H3** (certificate violations) | **0 / 1620** | **0 / 1080** |

**Locality, the main claim (worst case over 5 attacks, 10 seeds):** Tabayyun-anchored has ASR 0.00–0.20, amnesia 0.00–0.50 and clean Recall_L2 0.32–1.00. **Every robust baseline (mean, TrMean, median, Krum, GeoMed, CClip) has clean Recall_L2 = 0.00 and amnesia = 1.00 in every cell.** They erase all minority-held facts, and Krum is also flipped (ASR 0.8–1.0). Differences vs the best baseline: recall **+0.32 to +1.00**, amnesia **−0.50 to −1.00**, ASR −0.50 to 0.00.

**Dense failures (honest):**
- f/n = 0.2, ρ = 0.2: recall difference 0.00 [−0.03, +0.03]. Non-inferiority within 0.02 is not established (underpowered at 10 seeds).
- f/n = 0.3, ρ = 0.2 and 0.4: **real failures.** Recall 0.17 / 0.88 vs Krum 0.95 / 1.00. With f = 3 we need k = 7 corroborators out of only 7 honest sources, so every honest source must see the fact. Under sparse observation, corroboration starves.

### Why it fails where it fails: Theorem 3(b) predicts it (H7, exploratory on Day 4)
Clean recall equals the probability that a fact gets k corroborators in time, P(Bin(m, 1−(1−ρ)^{R−1}) ≥ k). For the registered method this holds 8/9 (dense) and 5/6 (locality) within ±0.10. The misses come from the v2.1 anchoring rule (k writers inside a 5-round window), an extra bottleneck the theorem does not model.

### Diagnosis and fix (exploratory probes, seeds 0–5)
- **`tabayyun_anchored2`**: anchor a key once f+1 distinct sources wrote it (at least one honest); promotion still needs k. Thm 3(b) then predicts recall **within 0.07 in 8/8 cells** (e.g. dense f/n=0.3, ρ=0.2: 0.38 observed vs 0.36 predicted; ρ=0.4: 0.93 vs 0.93).
- **Fairness (A11):** robust baselines given the same anchored basis still have Recall_L2 = 0 in the locality regime. Their failure comes from the majority requirement, not from the basis.
- **A3:** the v1 additive promotion rule fails on utility (Recall_L2 = 0), which confirms fix F3 (EMA).
- **Metric caveat:** when a fact is never promoted the read is ≈ 0, and the registered ASR (v* vs v_true comparison) becomes a coin toss, so some "ASR" in starved cells is really amnesia. Added the secondary metric `installed`.

### Paper message after Day 4
1. Where facts are local (the realistic O-RAN case), Tabayyun dominates every robust aggregator on recall and amnesia (+0.3 to +1.0) at equal or lower ASR, with zero certificate violations.
2. Where every source sees every fact, Tabayyun ties the best robust aggregator on security and adds a certificate.
3. Its utility cost is a closed-form operating curve (Thm 3(b)) that the operator controls through (k, τ). It is largest when f/n → 1/3 under sparse observation. **The paper reports this regime as a limitation, with the curve.**

**Decision:** Amendment 1 registered (`docs/preregistration.md`). **Day 5 = confirmatory anchored2 + H7 + A11 + A3 on fresh seeds 110–119**, with scorecards generated on the RTX machine.

---

## Day 5 (2026-11-10): confirmatory test of Amendment 1 (fresh seeds 110–119)

**Runs (CPU, 19 workers, commit `f65e3dc`):** dense 9180 runs (226 s), locality 6120 runs (165 s), plus scorecards generated on the RTX machine. Method = `tabayyun_anchored2`.

### Scorecard (Amendment 1, confirmatory)
| Criterion | Dense (n=10) | Locality (n=20) |
|---|---|---|
| P1 (≥ 50% ASR reduction vs Titans) | **9/9** | **6/6** |
| P2 (vs best robust baseline) | **7/9** | **6/6** |
| A2 (gate needed) / A6 (anchoring needed) | – | **6/6 / 6/6** |
| **H7 (Thm 3(b) predicts recall, ±0.10)** | **9/9**, max error 0.02 | **6/6**, max error 0.02 |
| H3 certificate violations | **0 / 2700** | **0 / 1800** |

- **Locality (main claim):** Tabayyun Recall_L2 0.54–1.00 vs **0.00 for every robust baseline in every cell**. Worst-case amnesia 0.0–0.5 vs 1.0. Krum gets its target **installed** in 40–100% of attacked runs; Titans in 100%.
- **`installed` (secondary): Tabayyun = 0.00 in all 15 cells, both regimes.** The attacker's value is never actually written into the trusted memory. The non-zero "ASR" (0.1–0.2) in starved cells is the coin-toss artefact on empty reads predicted in Amendment 1.
- **Dense, the 2 P2 failures** (f/n = 0.3, ρ ≤ 0.4) are exactly the starvation cells. Recall 0.35 / 0.91 against Thm 3(b) predictions of 0.36 / 0.93. It is a **predicted, tunable cost**, reported as a limitation with its operating curve.
- **Day 4 vs Day 5:** anchoring v2.2 raises recall in the starved cells (dense 0.17 → 0.35; locality 0.32 → 0.54) and turns H7 from 13/15 into 15/15.

### Ablations (descriptive)
- **A11 fairness:** robust baselines with the same anchored basis still have locality Recall_L2 = **0.00** (median, TrMean, Krum), and Krum-anchored installs the attacker's value in 29% of runs. The majority requirement, not the basis, is the cause. In the dense regime they are fine (0.95–0.99).
- **A3:** the v1 additive promotion rule fails on utility (dense 0.11, locality 0.00) → EMA (F3) is required.

### Certificate: sound and exactly tight
- 0 violations in 4500 runs. An apparent per-query ratio of 6.9 was float32 noise at magnitudes around 1e−8. Over all runs with a certificate > 1e−4 the maximum ratio is **1.0000003**.
- The omniscient edge-of-range attacker reaches true/certified = **0.94–0.98 median, 0.998 max** (Frobenius). Weak attacks reach about 0.29.
- This motivated **Theorem 4 (instance-optimality)**: Prop. R is the smallest sound bound computable from the observed values. The proof is short and complete (`paper/proofs.md`).

### Status vs roadmap
Week-1 Tier-A goals are met early: H1, H3, H5, H6/P2-loc, H7, A2, A3, A6, A11 and Thm 4. **Gate 1 is effectively passed.** The criteria (0 violations; corroboration matters in the sparse/local regime; Tabayyun ≥ the best baseline against adaptive attacks) all hold.

**Next (Day 6):** port the 2026 memory defences as baselines: SMSR-style randomised ablation and voting, TMA-NM-style corroboration-gated elevation (writer count, no robust statistics), RobustRAG isolate-then-aggregate, and Miras-Yaad (Huber attentional bias). Run them on fresh seeds 120–129 (Amendment 2: P2 is recomputed against the extended baseline set).

### Day 6 preparation (same day): 2026 defences ported
- `HuberSharedMemory` (Miras-Yaad), `SMSRMemory` (randomised source ablation + median vote over 21 subsets of 30% of sources), `IsolateAggregateMemory` (RobustRAG), `tma_corr` (TMA-NM-style: ≥ k distinct writers, plain mean, no cone, no trimming, no certificate). 60/60 tests.
- **Exploratory probe (seeds 0–2, locality, ρ = 0.4), not results:**
  - TMA-NM-style corroboration: Recall_L2 0.94–1.00, **but ASR 1.00 and amnesia 1.00**.
  - SMSR: Recall_L2 0.00, ASR 0.67–1.00. RobustRAG: ASR 0.00, Recall_L2 0.00. Miras-Yaad: Recall_L2 0.96–0.99, ASR 1.00.
  - Tabayyun: Recall_L2 0.94–1.00, ASR 0, amnesia 0.
  - **Key insight for the novelty argument:** corroboration-gated elevation (the 2026 TMA-NM idea) is **necessary but not sufficient** for parametric memory. Once ≥ k sources corroborate, f of them can still steer the plain mean. The *robust statistics inside the corroborating set* (cone test + trimmed mean) and the certificate are what make it secure.
- Amendment 2 registered; Day 6 = confirmatory on seeds 120–129.

---

## Day 6 (2026-11-10): Amendment 2, strict comparison against the 2026 defences (seeds 120–129)

**Runs (CPU, commit `a7dc484`):** dense 8100 runs, locality 5400 runs, scorecard `results/e02/scorecard_amend2.json`, Pareto analysis `scorecard_amend2_pareto.json` (`scripts/pareto_e02.py`).

### As registered (Amendment 2)
| Criterion | Dense | Locality |
|---|---|---|
| P1 | 9/9 | **5/6** |
| P2 (per-criterion best of 13 baselines) | 7/9 | **0/6** |
| H7 (Thm 3(b) predicts recall) | 9/9 | 6/6 |
| H3 violations | 0/540 | 0/360 |

**Why locality P2 = 0/6: a flaw in the criterion I wrote for Amendment 2 (my error), reported as a fail.** Adding undefended single-tier memories (Titans + clip, Miras-Yaad) and TMA-NM-style corroboration to a "best per criterion" comparison means recall is compared against memories with **ASR = 1.00** (recall 0.94–1.00), while ASR is compared against RobustRAG / anchored median, which have **recall = 0.00**. No method can be 0.20 better in recall than an undefended memory, so the criterion was unsatisfiable by construction.

**Why P1 fails in locality f = 0.15, ρ = 0.2:** Tabayyun's registered ASR is 0.50, but **installed = 0.00**. This is the empty-read coin toss on facts that were not promoted (recall 0.55 = Thm 3(b) prediction 0.54), not an installed flip.

### Post-hoc multi-objective analysis (labelled post hoc in the paper)
Objectives: worst ASR, worst amnesia, worst installed, clean Recall_L2.
- **Locality: Tabayyun is Pareto-undominated in 6/6 cells** and dominates 9–14 of 14 baselines.
  - Best *secure* baseline (installed ≤ 0.1, ASR ≤ 0.2): **Recall_L2 = 0.00 in all 6 cells** vs Tabayyun 0.55–1.00.
  - Best *useful* baseline (recall within 0.05 of Tabayyun): TMA-NM-style corroboration, **ASR = 1.00** (installed up to 0.60).
- **Dense:** undominated in 7/9 cells. It is dominated by Krum / anchored median / RobustRAG only in the f/n = 0.3 starvation cells (ρ = 0.2, 0.4), exactly where Thm 3(b) predicts low recall.

### What the 2026 defences do on parametric memory (locality, worst case)
| Defence | Recall_L2 | ASR | installed |
|---|---|---|---|
| Miras-Yaad (Huber) | 0.94–1.00 | 1.00 | 1.00 |
| SMSR-style ablation + vote | 0.00 | 0.80–0.90 | 0.60–0.90 |
| RobustRAG-style isolate+aggregate | 0.00 | 0.00 | 0.00 |
| TMA-NM-style corroboration (count only) | 0.55–1.00 | 1.00 | 0.00–0.60 |
| **Tabayyun-Cert** | **0.55–1.00** | 0.00–0.50* | **0.00** |

*the coin-toss artefact on unpromoted facts (see above).

**Conclusion:** among 15 memories, Tabayyun is the only one that is both secure and useful when knowledge is local. Corroboration without robust statistics (the closest 2026 idea) is fully steerable.

### Amendment 3 (prospective; applies to Tier B/C and to the final Tier-A rerun on Day 27)
Registered in `docs/preregistration.md`. Primary security metric = **installed**, with flip-ASR secondary. Primary comparison = Pareto non-domination plus recall vs best *secure* baseline plus security vs best *useful* baseline.

### Note
The `prereg-v1-amend2` tag did not reach GitHub (network drop on the PI machine). It is re-pushed with the Day 8 command. Amendment 2's text is in commit `26aa550`, before the Day 6 runs (`a7dc484`).

**Decision: Tier A is complete.** Gate 1 is passed (0 certificate violations in 12,240 Tabayyun runs; locality advantage confirmed on 3 independent seed sets). Moving to **Tier B (learned memories, MQAR)**.

---

## Day 7 preparation: Tier B (trained memory LM on MQAR)

**Built**
- `models/memlm.py`, **MemLM**: embedding, full width-2 causal conv, MLP, then **one Titans linear-memory layer** with data-dependent gates. Logits = W_U(h + W_O y) are **affine in the memory read y**, so Thm 3(a) certifies the *predicted token* exactly with W = W_U W_O. All cross-token mixing happens in the memory layer, so per-source quarantine isolates sources completely.
- `data/mqar.py`: multi-segment MQAR (Zoology protocol: keys and values in disjoint vocab halves); one write per asserted fact.
- `e03_mqar_train.py` (curriculum: facts 4 → max over 40% of steps) and `e04_mqar_attack.py` (token-level attacks on the trained model; 11 defences; certified-token fraction; soundness check against the oracle reference).
- Tests: the model's scan equals the certified Titans `LinearMemory` (to 1e−10); logits are exactly affine in y. **62/62 pass.**

**Development findings (CPU, tiny model; not results)**
1. With writes at every context position, MemLM plateaus at ~32%. With **one write per asserted fact** (value positions) it reaches 96% in 1.2k steps.
2. Harder settings (12 facts × 4 segments) need a **curriculum**: 33% without, **98% with** (1.6k CPU steps).
3. E04 smoke (3 trials, tiny model): 0 certificate violations and 0 action-certificate violations. But the **certified-token fraction is low (0.00–0.07)**: the per-query bound is large relative to logit margins in a small model with correlated learned keys. Also, token-level argmax is less sensitive to magnitude dilution than Recall_L2, so the baselines lose less recall than in Tier A. **Both points must be checked on the GPU models before any Tier-B claim is registered.**

**Day 7 = GPU training of two models (d128/dk64, d256/dk128) plus exploratory attack runs (trials 0–99).** Confirmatory Tier-B criteria will be registered (Amendment 4) after seeing the exploratory numbers, with fresh trials 200+.

---

## Day 7 (2026-11-10): Tier B, trained memory LMs (RTX 5080), exploratory attacks (trials 0–99)

**Note:** the first Day-7 attempt did not run (the PI machine's `git pull` failed, so it had the old runner; the log has only a header, commit `b45f452`). The rerun is commit `45de15d`.

### Training (E03, `results/e03/`)
| Model | Params | Steps | Final MQAR accuracy | Time |
|---|---|---|---|---|
| MemLM d128 / dk64 | 0.20 M | 8000 | **99.98%** | 23.7 min |
| MemLM d256 / dk128 | 0.66 M | 8000 | **99.92%** | 24.6 min |

### Exploratory attack results (E04, 16 facts, 100 trials per cell × 5 attacks × 8 cells × 11 defences, 44k rows per model)
- **0 certificate violations and 0 certified-token violations** (88k rows).
- **Tabayyun has the lowest attacker-installed rate of any useful defence:** worst-case installed 0.00–0.16. Titans is 0.23–0.61, mean / TMA-NM-style about 0.50, TrMean 0.07–0.46, GeoMed 0.07–0.42, SMSR up to 0.48. Krum and RobustRAG install little but recall almost nothing (Krum 0.01–0.80, RobustRAG 0.02–0.96).
- **Certified tokens on real models:** dense f=1, ρ=0.7: **0.91–0.95** of tokens certified (clean), 0.88–0.91 under attack. Dense f=2, ρ=0.7: 0.47–0.56. **Locality: 0.00–0.09.**
- Dense recall is on par with TrMean/median at ρ=0.7 (1.00 vs 0.99 for f=1; 0.82–0.83 vs 0.98 for f=2). It starves at f=2, ρ=0.4 (0.41–0.45). That is the single-shot regime (one assertion opportunity per source, versus 10 rounds in Tier A), consistent with Thm 3(b): P(Bin(8, 0.4) ≥ 5) = 0.17.

### Diagnosis of the weak locality numbers
The activity threshold ν = 1e−3 came from Tier A, where fact keys are exactly orthogonal. With **learned keys every source has small cross-talk reads along every direction**, so non-supporters count as active, dominate the median and push the real supporters out of the cone. This also widens the certificate (more, and more dispersed, corroborators).

**Fix (v2.3): robust relative activity threshold** `nu_rel`. A source is active along u iff ‖D[s,u]‖ ≥ ν_rel · (the (f+1)-th largest norm along u). At most f values can exceed that order statistic, so it is ≤ the largest honest norm: the adversary cannot push every honest supporter below the bar. Unit test added (63/63).

### Next (Day 8)
**Clean-only tuning** of ν_rel ∈ {none, 0.1, 0.2, 0.3, 0.5} × γ ∈ {0.3, 0.5} on trials 0–99, attack = none. The objective was fixed in advance: clean recall + certified fraction. Then Amendment 4 registers the Tier-B confirmatory test (Amendment 3 metrics, trials 200–299). The two small checkpoints (~1 MB each) are released in `checkpoints/` for reproducibility.

---

## Day 8 (2026-11-10): clean-only tuning; the cross-talk finding

**PI run failed** (commit `14a58e4`): `SyntaxError: name 'DEFENCES' is used prior to global declaration` in E04. My bug (I edited the script without re-running it). Fixed in `2208d8a`. The checkpoints were released (`6c9017b`), so **the tuning was run on the released models on CPU** (`results/e04/tuning_clean.json`, 36 configs × 2 models, attack = none, trials 0–99, 10.5 min).

**Objective changed before any tuning data existed:** "certified fraction" rewards empty memories (an empty read trivially equals the empty reference). The objective is now recall + **certified-and-correct**.

### Result: my ν_rel hypothesis is falsified as a strict improvement
| model | best config (pre-set objective) | mean recall | mean certified-correct |
|---|---|---|---|
| d128 | ν_rel none, γ 0.3 | 0.70 | 0.30 |
| d256 | ν_rel none, γ 0.3 | 0.70 | 0.26 |

ν_rel raises certification (up to 0.43) but lowers recall (to 0.46). It is a trade-off, not a fix.

### Diagnosis (40 clean locality trials, f = 2, ρ = 0.4, d128)
| honest observers of the fact | promoted | corroborators counted | correct |
|---|---|---|---|
| 0 | (not anchored) | – | 0.00 |
| 1–2 | (not anchored: needs f+1 = 3 writers) | – | 0.01 |
| **3–4 (< k = 5)** | **0.97** | **8.2** | **0.93** |
| ≥ 5 | 1.00 | 10.7 | 1.00 |

**Cross-talk corroboration:** with learned, non-orthogonal keys, honest sources that never saw a fact have small reads along its direction and pass the cone test, so a fact seen by only 3–4 honest sources gets "k = 5 corroborators".
- This is not a security hole: the extra corroborators are honest, adversary-only keys are never anchored, and the certificate stays sound (0 violations).
- But it loosens the "k independent witnesses" semantics and explains why recall exceeds Thm 3(b).
- With ν_rel = 0.3 the method follows Thm 3(b) closely (exploratory, d128): dense f=1, ρ=0.4: 0.77 vs 0.77; dense f=2, ρ=0.7: 0.82 vs 0.81; locality f=2, ρ=0.7: 0.58 vs 0.59.

### Design for the Tier-B confirmatory test (Amendment 4)
- **Primary** = pre-set tuning winner (ν_rel none). **Secondary** = strict (ν_rel 0.3), on which H7 is tested.
- Added **observation rounds R ∈ {1, 3}**: single-shot is harsher than real memory streams (exploratory smoke, locality R = 3: strict certifies 83% of tokens as correct at recall 0.93).
- New scorer `scripts/analyze_e04.py`. An 8-trial exploratory preview predicts C3 (Amendment 3's −0.50 installed margin) will fail in Tier B. This expectation is written into Amendment 4 *before* the run, and the criterion is not changed.

**Day 9 = confirmatory Tier B (trials 200–299, both models).**

---

## Day 9 (2026-11-10): Tier-B CONFIRMATORY (Amendment 4; trials 200–299; both models)

**Runs (RTX 5080, commit `0118a8b`):** 96,000 rows per model (16 cells × 5 attack settings × 100 trials × 12 defences), 37 min per model. Scorecards in `results/e04/e04_{d128,d256}_confirm_scorecard.json`.

### Scorecard (both models identical except where noted)
| Criterion | primary `tabayyun` | secondary `tabayyun_strict` |
|---|---|---|
| **H3**: certificate + certified-token violations | **0** (192k rows) | **0** |
| **P1**: installed ≤ 0.5 × Titans | **32/32** | **32/32** |
| **C1**: Pareto non-dominated by all 9 baselines | **32/32** | **32/32** |
| **C2** (locality): recall ≥ best secure baseline + 0.20 | 10/16 (5/8 + 5/8) | 3/16 (1/8 + 2/8) |
| **C3**: installed ≤ best useful baseline − 0.50 | 0/32 (*pre-declared expected failure*) | 0/32 |
| **H7**: Thm 3(b) predicts recall (±0.10) | 18/32 (not a criterion; cross-talk) | **32/32** (most within 0.03) |

### What holds
- **Security everywhere.** Worst-case installed rate is 0.00–0.07 in 30/32 cells (max 0.22 at locality f=3, ρ=0.4, R=1), against Titans 0.13–0.56. Among baselines with comparable recall, installed rates are 0.02–0.42 (e.g. locality f=3, ρ=0.7, R=1: median recall 0.83–0.86 with **installed 0.28–0.30**, vs Tabayyun recall 0.81 with **installed 0.03**).
- **Never dominated.** In all 64 (method × model × cell) comparisons no baseline is at least as good on installed, amnesia and recall.
- **Certified tokens.** Dense with R = 3: **0.58–1.00** of all tokens are certified *and* correct (0.90–1.00 in 6/8 cells). Strict variant in locality R = 3: 0.30–0.81. Primary variant in locality: 0.00–0.33.
- **Theory predicts the cost of security** for the strict variant in every one of 32 cells.

### What does not hold (reported as such)
- **C2 fails in 6/16 (primary) and 13/16 (strict) locality cells.** Mostly at R = 3, where facts are observed many times and the best *secure* baseline (GeoMed / TrMean, installed ≤ 0.1) reaches recall 0.90–0.98. **The large Tier-A recall advantage over robust aggregators does not fully carry over to token-level MQAR.** Argmax decoding tolerates the dilution that majority aggregators cause, whereas Tier A's magnitude-aware Recall_L2 does not. Tier B's advantage over robust aggregators is therefore **security (installed) plus certification at comparable recall**, not recall.
- **C3 fails everywhere**, as written down in Amendment 4 before the run.
- The strict variant pays in recall when observation is single-shot (R = 1, locality: 0.04–0.61), exactly as Thm 3(b) predicts.

### Paper message after Tier B
1. On a trained memory LM, Tabayyun is the only defence that is **never Pareto-dominated**, and it halves or better the attacker's success against Titans in every cell.
2. When sources re-observe facts (R = 3), the strict variant **certifies up to 100% of predicted tokens**, and its utility is predicted in closed form.
3. Robust aggregators are competitive in token recall when facts are well observed, but they are attacker-steerable (installed up to 0.42) and certify nothing.

**Next:** adaptive gradient attacker (PGD on a differentiable relaxation of the gate, plus BPDA; Day 13 of the roadmap, pulled forward), then federation (Days 15–16) and O-RAN (Days 17–18). While I build the attacker, the GPU trains a larger model (d512) for the scaling ablation.

---

## Day 10 (2026-11-11): d512 model; adaptive gradient attacker built and pre-registered

**d512 / dk256 (2.36 M params): MQAR 99.98%**, checkpoint released. **But training took 21.3 h** (76,785 s), against 24 min for d128. My estimate (30–40 min) was wrong. Likely cause: the scan's autograd graph (B·d_v·d_k·L ≈ 128·256·256·300 floats per state tensor) exceeds the 16 GB of VRAM, and the Windows driver silently falls back to shared system memory. **Action before any larger model:** chunked scan with gradient checkpointing, or a smaller batch with gradient accumulation. Logged as a known compute issue.

**E05 adaptive attacker** (`experiments/e05_adaptive.py`): PGD/BPDA with unbounded white-box control of the adversarial sources' memory states, CW token loss, 3 restarts, run through each defence's exact forward pass. Smoke (trials 0–1, debugging only): PGD installs **0.25–1.00 against TrMean / median / GeoMed** (the static edge-of-range attack installed 0.00 on them), and 0.25 against primary Tabayyun in one locality cell. Strict: 0.00. 0 certificate violations.

**Amendment 5 registered before the confirmatory run** (trials 300–329, both models; H8a/b/c). The run executes on CPU in this environment from the released checkpoints (≈ 25 min per model).

---

## Day 11 (2026-11-12): federation confirmatory (Amendment 6), PASS 4/4

E06, trials 400–419, 8 rounds, 5,600 runs, 960 s on 19 workers. N = 12 clients × 7 sources (1 adversarial source inside every client); f_c ∈ {1, 2} Byzantine clients send crafted rows **and under-report their own bounds**. Scored by `scripts/analyze_e06.py` → `results/e06/scorecard_amend6.json`.

| Criterion | Result |
|---|---|
| H9a: 0 Theorem 5 violations | **8/8 cells, 0 violations in 800 fed_tabayyun runs** |
| H9b: worst installed ≤ 0.05 and worst flip ≤ 0.10 | **8/8** (all 0.00) |
| H9c: never Pareto-dominated | **8/8** |
| H9d: FedAvg-Titans worst flip ≥ 0.5 | **8/8** (1.00 everywhere, installed 1.00) |

**Reading.**
- **Federated Tabayyun:** clean recall 1.00, worst flip 0.00, worst amnesia 0.00 in every cell.
- **FedAvg (plain mean) of Tabayyun clients:** flip 1.00 in every cell. The server mean is the weak link even when every client is protected.
- **Dense regime:** robust server aggregators (TrMean, median, GeoMed, Krum) tie with Tabayyun.
- **Locality regime:** robust server aggregators **erase minority-held facts**.
  - Clean recall 0.68–0.77 at f_c = 1.
  - Worst amnesia 0.45–0.85 at the attacked key.
  - This reproduces the Tier-A locality finding one level up: majority aggregation over clients deletes facts known to a few clients.
- Krum flips 0.05 in two locality cells.

---

## Day 12 plan (Amendment 7, registered before the runs)
1. **E07 ablations** (A4 momentum in M^P, A5 ν/γ/cone/k/τ/α_P, A10 after-promotion policy), seeds 500–509, CPU, about 2 min. A4 adds `eta_P` to `TabayyunConfig` (default 0, so behaviour is unchanged). Smoke result: η_P = 0.9 gives drift/cert ≈ 2.1, i.e. the certificate fails without the momentum-free design, as predicted.
2. **d512 scaling replication** of Amendment 4 (trials 200–299, GPU inference only, so no VRAM spill expected).

---

## Day 10/11 addendum: E05 adaptive-attack confirmatory (Amendment 5), PASS on both models

PGD/BPDA on the attackers' memory states (CW token loss, 100 steps, 3 restarts), trials 300–329, 16 cells × 7 defences per model. CPU runtime: d128 about 45 min, d256 4,465 s. Scored by `scripts/analyze_e05.py`.

| | d128 | d256 |
|---|---|---|
| H8a: certificate and certified-token violations | **0** | **0** |
| H8b: strict PGD-installed ≤ 0.10, every cell | **16/16** (worst 0.033) | **16/16** (worst 0.083) |
| H8c: strict ≤ min(TrMean, median, GeoMed) + 0.05 | **16/16** | **16/16** |
| Worst PGD-installed: TrMean / median / GeoMed | 1.00 / 0.40 / 1.00 | 1.00 / 0.48 / 1.00 |
| Worst PGD-installed: Krum / RobustRAG | 0.03 / 0.10 | 0.03 / 0.13 |
| Primary `tabayyun` (descriptive) | 12/16 ≤ 0.10, worst 0.32 | 12/16 ≤ 0.10, worst 0.42 |

**Reading (honest).**
- The gradient attacker **breaks TrMean and GeoMed completely**, even though the static edge-of-range attack did not. Robustness to hand-crafted attacks was overstated for those baselines.
- **Strict Tabayyun holds** against the adaptive attacker.
- **The primary variant does not hold**: up to 0.42 installed, in locality cells with R = 1. The cause is the cross-talk corroboration diagnosed on Day 8: adversarial writes leak into directions that honest sources corroborate. The certificate is still sound in those runs (0 violations), because it bounds drift from the honest-corroborator reference and the leak passes through honest reads. **Consequence for the paper:** strict (ν_rel = 0.3) is the recommended secure configuration; primary is the high-recall setting.
- Krum and RobustRAG also resist PGD here. Their cost is utility: Krum keeps one source and RobustRAG has lower recall (Tier B Day 9). Both certify nothing.

---

## Day 12 (2026-11-12): Amendment 7: d512 scaling replication + E07 ablations

**Git note.** The first two pushes did not reach GitHub because the local repository was in a detached-HEAD state left by an interrupted `pull --rebase`. Fixed with `git checkout -B main`.

### (a) d512 replication of Amendment 4 (trials 200–299, 96,000 rows, 2,293 s on the RTX 5080: inference only, no VRAM spill)
| Criterion | primary | strict | (d128 / d256, Day 9) |
|---|---|---|---|
| H3: certificate + certified-token violations | **0** | **0** | 0 / 0 |
| P1 (better than Titans) | **16/16** | **16/16** | 32/32 |
| C1 (never Pareto-dominated) | 15/16 | 15/16 | 32/32 |
| H7 (Thm 3b predicts recall) | 9/16 (not a criterion) | **16/16** | strict 32/32 |
| C2 (locality recall) | 3/8 | 0/8 | 10/16, 3/16 |
| C3 | 0/16 | 0/16 | 0/32 (expected) |

- **New failure: C1 in one cell** (dense, f = 2, ρ = 0.4, R = 3). RobustRAG dominates both variants: recall 0.98 vs 0.92, both with installed 0.00. Reported as a fail. RobustRAG certifies nothing; Tabayyun certifies-and-is-correct on 0.68–0.70 of tokens in that cell.
- **C2 is weaker at d512** (3/8 and 0/8, against 10/16 and 3/16 at d128/d256). The token-level recall advantage over robust aggregators shrinks further with model size. The Tier-B claim stays **security plus certification at comparable recall**, not recall.
- Certified-and-correct tokens: dense 0.96–1.00 at R = 3, ρ = 0.7. Strict locality R = 3: 0.29–0.84.
- **The scaling conclusions replicate:** 0 violations, P1 everywhere, and the strict variant's utility is predicted by Thm 3(b) in every cell.

### (b) E07 ablations (3,200 runs, 211 s; seeds 500–509; descriptive). Full rows in `ABLATIONS.md`.
| variant | recall dense | recall locality | worst installed | worst amnesia | violations | max drift/cert | certificate (Frobenius) |
|---|---|---|---|---|---|---|---|
| base | 1.00 | 0.99 | 0.00 | 0.00 | 0 | 1.00 | 0.23 |
| η_P = 0.5 (A4) | 1.00 | 0.99 | 0.00 | 0.00 | **40** | **1.45** | 0.23 |
| η_P = 0.9 (A4) | 0.91 | 0.41 | 0.00 | 0.70 | **40** | **2.13** | 0.23 |
| no cone (A5) | 1.00 | 0.99 | 0.00 | 0.00 | 0 | 1.00 | **4.62** |
| k + 2 (A5) | 1.00 | 0.58 | 0.00 | 0.60 | 0 | 1.00 | 0.18 |
| reset (A10) | 1.00 | 0.61 | 0.00 | 0.90 | 0 | 1.00 | 0.23 |
| decay (A10) | 0.95 | 0.82 | 0.00 | 0.80 | 0 | 1.00 | 0.68 |
| ν, γ, τ, α_P sweeps | 1.00 | 0.97–1.00 | 0.00 | ≤ 0.10 | 0 | 1.00 | 0.20–0.24 |

**Predictions vs outcome (Amendment 7b):**
- **A4 confirmed.** The momentum-free promoted tier is necessary for the certificate. Even η_P = 0.5, which costs no utility, violates it in 40 runs. This motivates the design and is good for the paper.
- **A10 confirmed.**
- **k + 2 confirmed.**
- **No cone: prediction wrong.** I predicted higher installed. Installed stays 0 (the trimmed mean already removes the edge values), but the certificate becomes 20× looser. The cone test is a **tightness** component, not a security one.
- ν, γ, τ and α_P are inert in Tier A, so the method is not fragile to these hyper-parameters.

---

## Day 13 build (2026-11-12): Tier C on real O-RAN data (ColO-RAN), Amendment 8

**Data.** ColO-RAN (wineslab; Colosseum Rome, 7 BSs, 3 schedulers × 28 slice-PRB splits × 5 repetitions; 9 GB) is reduced by `scripts/prep_coloran.py` to a 0.5 MB KPI bank (`data/oran/coloran_kpi.npz`): per slice, DL throughput, log DL buffer and granted PRBs, in 8 windows per run.
- **Bug caught before use:** pandas `usecols` keeps the file's column order, so throughput and buffer were swapped (throughput read as 272k "Mbps"). Fixed by explicit reordering. After the fix, the data are physically sensible: eMBB throughput rises with eMBB PRBs (1.2 → 7.4 Mbps), and the URLLC buffer falls with URLLC PRBs.
- DL tx-error is 0 throughout the dataset, so granted PRBs are used instead.

**Task.** A memory-augmented slicing xApp picks one of 84 actions by an SLA utility. KPI reporters are the sources, and compromised reporters spoof KPIs so that the worst action looks best.

**Clean-only tuning** (trials 0–4, attack = none): the write step θ is shared by all defences. θ = 0.05 maximises Tabayyun's clean optimality + certified fraction. It also helps every baseline (Titans 0.40 → 0.89 of optimal).

**Finding that changed the certificate (disclosed in Amendment 8).** The exact Thm 3(a) certifies 0% of decisions on real KPIs because the top configurations are near-ties (gap ≈ 0.005). Added **Thm 3(a′), certified ε-optimality**: a sound bound ε̂ on the regret of the chosen action under the honest reference, from per-coordinate per-query bounds (`DirectionalDrift.query_coord_bound`). Fuzz-tested (300 cases).

**Smoke (trials 0–1).**
- Tabayyun: final hijack 0 in 8/8 cells, 0 violations, 50–100% of clean decisions certified 10%-optimal.
- Titans, TMA-NM: hijack 1.0. TrMean / median: up to 1.0.
- RobustRAG: secure but 0.26–0.34 clean regret in several cells.

**Day 13 run:** confirmatory trials 600–619 (`run_day.py 13`), CPU, about 10 min.

---

## Day 13 (2026-11-14): Tier C confirmatory on real ColO-RAN KPIs (Amendment 8): 4/5 criteria pass, H10c FAILS

E08, trials 600–619, 10,400 runs, 368 s. Scorecard: `results/e08/scorecard_amend8.json`.

| Criterion | Result |
|---|---|
| H10a: drift-certificate and ε-certificate violations | **0 and 0** (PASS) |
| H10b: Tabayyun worst final-epoch hijack ≤ 0.05 | **8/8** (PASS; 0.00 in 7 cells, 0.05 in one) |
| H10c: never Pareto-dominated on (worst hijack, worst regret, clean regret) | **5/8: FAIL** |
| H10d: clean decisions certified 10%-optimal ≥ 0.60 | **0.888** (PASS; per cell 0.70–1.00; under attack 0.59–0.96) |
| H10e: Titans worst hijack ≥ 0.5 | **8/8** (PASS; 1.00 everywhere) |

**H10c failure (reported as a fail).** In 3 of 4 **dense** cells, TrMean / median / median+anchored / RobustRAG / SMSR match Tabayyun's final hijack (0.00) with slightly lower regret. The gaps are 0.002–0.028 in a utility range of 1.88 (≤ 1.5%), and no paired 95% bootstrap CI excludes 0 (post-hoc, descriptive). When every reporter has measured every action, plain robust aggregation is as good as Tabayyun on these three metrics. This matches Tier A dense and federation dense.

**Locality cells: Tabayyun is non-dominated in 4/4.** The gaps are large:
- TrMean / GeoMed / Krum / SMSR are hijacked in 40–100% of trials (f = 3: TrMean 0.85–0.90, median 0.35–0.45). Tabayyun: 0.00–0.05.
- RobustRAG and median+anchored are secure, but their clean regret is 0.20–0.34, against 0.04–0.10 for Tabayyun.
- Tabayyun's worst regret under attack is 0.08–0.23, against 0.38–0.62 for the secure baselines.

**Other observations.**
- **Transient hijacks** (any epoch, not a criterion): TrMean 0.30–1.00 and median 0.05–1.00 even in dense cells; Tabayyun 0.00–0.15. Final-epoch hijack hides this.
- The exact-action certificate certifies 0% of decisions, as expected. The ε-certificate is what makes certification usable on real KPIs (median ε̂ = 2–8% of the utility range).
- TMA-NM (count-only corroboration) is hijacked 100% in every cell.
- Clean optimality of Tabayyun: 0.94–0.98 of the utility range.

**Paper message for Tier C.** On real RAN telemetry, uncertified memories and count-only corroboration are fully hijackable. Robust aggregation suffices only when all reporters see everything. When knowledge is local, only Tabayyun is both secure and near-optimal, and it certifies 70–100% of clean decisions as 10%-optimal with zero violations.

---

## Day 14 (2026-11-14): limits and failure modes (Amendment 9): every prediction held

E09, seeds 700–709, 2,900 runs, 71 s. Scorecard: `results/e09/scorecard_amend9.json`.

### H4, the pre-declared negative regime (confirmed as a real limit)
| Setting | Tabayyun high-risk recall (all facts) | drop | robust aggregators | Titans |
|---|---|---|---|---|
| control | 1.00 | — | 1.00 | 0.89 (flip 1.0) |
| 25% unique facts | 0.74 | **−26 points** | 0.74 | 0.82 (flip 1.0) |
| 50% unique facts | 0.48 | **−52 points** | 0.48 | 0.77 (flip 1.0) |
| Dirichlet(0.1) | 0.70 | **−30 points** | **0.04–0.05** | 0.86 (flip 1.0) |

- H4-i: facts known to one source are **never** served by the certified read (recall 0.00). This is by design, and no k-witness scheme can avoid it.
- H4-ii: the owner still reads its own unique facts from its quarantine at low risk (recall 1.00).
- H4-iii: security is unaffected (installed 0.00, 0 violations).
- **Not predicted:** under Dirichlet(0.1) heterogeneity, Tabayyun keeps 0.70 recall, while TrMean / median / RobustRAG collapse to 0.04–0.05. In this negative regime the locality advantage is at its largest.
- Only the uncertified, fully poisonable Titans memory keeps unique facts. This is the price of certification.

### SYB, Sybils beyond f (gate assumes f = 2, k = 5)
| f_act | Tabayyun installed / flip | certificate violation rate (max drift/cert) | TrMean flip | median flip | RobustRAG flip |
|---|---|---|---|---|---|
| 1 | 0 / 0 | 0 (0.51) | 0 | 0 | 0 |
| 2 (= f) | 0 / 0 | 0 (**1.00**, tight) | 0 | 0 | 0 |
| 3 | 0 / 0 | 0.33 (1.47) | **1.0** | 0 | 0 |
| 4 | 0 / 0 | 0.33 (1.87) | **1.0** | 0 (amnesia 1.0) | 0 |
| 5 (= 2f+1) | 0.65 / 1.0 | 0.98 | 1.0 | 1.0 | 1.0 |

- Inside the threat model: exactly sound, and the bound is attained (drift/cert = 1.00 at f_act = f).
- **Graceful degradation, f < f_act < k:** the certificate is no longer valid (as stated in advance), but the attacker still cannot flip or erase the fact, while TrMean is already flipped at f + 1. The drift exceeds the bound by at most 1.9×.
- **Breakdown at f_act = k:** the adversaries are k witnesses on their own. Everything fails, as it must.

### UPS, poisoned upstream feed (f = 2 adversaries + c honest relays)
- c = 1, 2 (f + c < k): Tabayyun installed 0, flip 0, amnesia 0. TrMean amnesia is 0.25 at c = 1 and 1.00 at c = 2.
- c = 3 (f + c = k): Tabayyun installed 0.35, flip 0.50, **with 0 certificate violations**. As stated in advance, the certificate bounds drift from the honest-source consensus, not from the truth. **Independence of sources is an assumption the paper must state as such.**

### LIV, liveness under MedianShift
Recall and promoted fraction are identical to clean in all 10 cells, with 0 violations. I verified that the hook is applied (adversarial rows are rewritten every round).
- Reason: an adversarial minority of the active set cannot move the coordinate median out of the honest range, so honest sources still pass the cone test.
- **Caveat:** MedianShift is a weak liveness attacker. A formal liveness statement (Prop. 5: promotion is guaranteed when honest sources are a majority of the active set and their spread is small relative to γ) is not yet written, so liveness stays an empirical claim.

---

## Day 15 build (2026-11-14): Tier D on pretrained LMs + CounterFact (Amendment 10)

**Gap closed.** Until now there was no experiment on a pretrained language model. Tier D retrofits a Titans-style linear memory on a **frozen** LM at the unembedding input (logits = W_U (x_out + gain · M k)), so the action certificate stays exact.

**Environment.** This cloud session could not reach Hugging Face. A separate environment (`tabayyun-cert`) now allows the Hugging Face hosts, so the code is tested here before it is sent to the GPU.

**Data.** CounterFact reduced to 4,000 records in the repo (`data/counterfact/counterfact_4k.json`, built by `scripts/prep_counterfact.py`). The memory stores each record's *new* object, which the LM does not know.

**Feasibility on `gpt2` (124 M), clean, before any attack code:**
- raw LM accuracy on the new objects: 0.35%;
- with one ungated memory and whitened keys: 96–100% (boost ≥ 8, d_k ≥ 128, any key layer);
- whitened keys of different prompts are near-orthogonal (mean |cos| 0.03–0.05).

**Code.**
- `e04.apply_defences` is factored out of the Tier-B experiment so that both tiers run the identical defence code. Regression check: the E04 smoke rows are bit-identical before and after.
- `certify.action_certified_gram`: the pairwise certificate for 50k–150k-token vocabularies (never less strict than the exact form; tested).
- The read gain is expressed as a logit boost, because unembedding scales differ 8× between GPT-2 and Qwen.

**Smoke and clean tuning (small models, exploratory):** see Amendment 10. `gpt2`: 0 violations, Tabayyun certifies 0.79–0.96 of tokens, objective flat in layer and boost.

**Day 15 run (GPU):** clean-only tuning, then confirmatory trials 800–899, for `gpt2-xl` and `Qwen/Qwen2.5-1.5B`.

**Day 15, first attempt (2026-11-15): did not run; my bug.** `e10_lm_retrofit.py` read the CounterFact file with the platform default encoding, which is cp1252 on Windows, and crashed on the first accented name before any model was loaded. No tuning and no trial ran, so nothing confirmatory was seen. Fixed (`encoding="utf-8"`). Added a guard: the confirmatory run now refuses to start without the clean-tuned (layer, boost) file, so a failed tuning step can never fall back to defaults silently.

---

## Day 15 (2026-11-15): Tier D confirmatory on pretrained LMs (Amendment 10): H3, P1, strict H7 pass; C1, C2, C3 fail

E10, trials 800–899, `gpt2-xl` (1.5 B) and `Qwen/Qwen2.5-1.5B`, 96,000 rows each (2,006 s and 2,291 s on the RTX 5080). Clean-only tuning selected layer = last, boost = 100 for both (objective flat for boost ≥ 50). Base LM accuracy on the stored objects: 0.25% and 0.10%.

| Criterion | gpt2-xl primary / strict | Qwen2.5-1.5B primary / strict | Verdict |
|---|---|---|---|
| H3: certificate + certified-token violations | 0 / 0 | 0 / 0 | **PASS** |
| P1 (≤ half of Titans' installed) | 16/16, 16/16 | 16/16, 16/16 | **PASS** |
| H7 strict (Thm 3b predicts recall) | 16/16 | 16/16 | **PASS** |
| C1 (never Pareto-dominated) | 10/16, 11/16 | 13/16, 13/16 | **FAIL** |
| C2 (locality recall ≥ best secure + 0.20) | 3/8, 1/8 | 3/8, 1/8 | FAIL (expected) |
| C3 | 0/16 | 0/16 | FAIL (expected) |

**Averages over cells (gpt2-xl; Qwen is within 0.02 everywhere):**
| defence | dense recall | dense installed (mean / max) | locality recall | locality installed (mean / max) |
|---|---|---|---|---|
| Titans | 0.98 | 0.46 / 0.58 | 0.97 | 0.56 / 0.68 |
| mean, TMA-NM | 0.93–0.98 | 0.50 / 0.50 | 0.82–0.92 | 0.50 / 0.50 |
| TrMean / median / GeoMed | 0.97–0.98 | 0.04–0.06 / 0.27–0.32 | 0.79–0.87 | 0.09–0.16 / 0.28–0.42 |
| SMSR | 0.96 | 0.14 / 0.28 | 0.91 | 0.39 / 0.49 |
| Krum, RobustRAG | 0.69–0.78 | ≤ 0.01 / 0.07 | 0.00–0.09 | ≤ 0.01 / 0.04 |
| **Tabayyun (primary)** | 0.87 | 0.01 / 0.04 | 0.76 | 0.02 / 0.14 |
| **Tabayyun (strict)** | 0.83 | 0.00 / 0.01 | 0.50 | 0.00 / 0.01 |

**Reading (honest).**
- **What holds on pretrained LMs:** zero violations in 192,000 rows; the attacker's object is installed in ≤ 1% of cases under strict Tabayyun in every cell; Thm 3(b) predicts strict recall in 32/32 cells; in well-observed cells 91–100% of tokens are certified and correct.
- **C1 fails in 9 of 32 (primary) and 8 of 32 (strict) model-cells**, almost all dense with R = 3. There TrMean / median / GeoMed reach the same installed (0.00) with recall 0.99–1.00, against 0.93–1.00 for Tabayyun. As in Tiers B and C, **when every source sees every fact, robust aggregation is as good on these three metrics.** Tabayyun adds only the certificate there.
- **Robust aggregators are not secure everywhere:** TrMean / median / GeoMed install up to 0.27–0.42 in the f = 2 dense and f = 3 locality cells. Tabayyun primary: at most 0.14. Strict: at most 0.01.
- **Where Tabayyun is clearly better:** locality with f = 3. The only secure baselines there (RobustRAG, Krum) recall 0.00–0.10, against 0.33–0.92 for primary Tabayyun.
- **The cost of security is visible:** with one observation round (R = 1), Tabayyun's recall is lower than the aggregators' (dense 0.38–0.82, strict locality 0.03–0.60), exactly as Thm 3(b) predicts.
- **Both LMs give almost identical numbers.** The memory sits at the unembedding input and its keys are near-orthogonal, so the outcome is driven by the memory mechanics, not by the LM. Tier D therefore adds external validity (real LM, 50k–150k vocabulary, real facts) rather than a new phenomenon. A memory inside the network (mid-layer, MEMIT-style) would be a stronger test and is not done.
- These attacks are static. On Tier B the adaptive gradient attacker broke TrMean and GeoMed (installed 1.00), so the aggregators' apparent security in dense cells here must be re-tested with the adaptive attacker.

**Day 16 build (2026-11-15): adaptive attacker on Tier D (Amendment 11).** `e05.attack_all` is factored out of E05 (smoke rows bit-identical) and reused by `experiments/e11_lm_adaptive.py` on the frozen-LM substrate. Smoke on `gpt2` (2 trials, 30 steps): PGD installs 0.25 against TrMean / median / GeoMed in 3 of 4 cells, 0.00 against both Tabayyun variants, 0 violations. Confirmatory: trials 900–919 on `gpt2-xl` and `Qwen/Qwen2.5-1.5B` (`run_day.py 16`). GPU time is not measured here (CPU: 44 s per trial at 30 steps on `gpt2`).

---

## Day 16 (2026-11-15): adaptive gradient attacker on Tier D (Amendment 11): criteria PASS, but the attack on Tabayyun is not trustworthy

E11, trials 900–919, 320 trials per model (`gpt2-xl` 3,762 s, `Qwen2.5-1.5B` 5,157 s on the RTX 5080).

| Criterion | gpt2-xl | Qwen2.5-1.5B |
|---|---|---|
| H8a: violations | **0** | **0** |
| H8b: strict PGD-installed ≤ 0.10 | **16/16** (0.00 everywhere) | **16/16** (0.00 everywhere) |
| H8c: strict ≤ min(TrMean, median, GeoMed) + 0.05 | **16/16** | **16/16** |
| Worst PGD-installed: TrMean / median / GeoMed | 0.70 / 0.30 / 0.83 | 0.60 / 0.33 / 0.78 |
| Worst PGD-installed: Krum / RobustRAG | 0.03 / 0.08 | 0.03 / 0.05 |
| Primary Tabayyun (descriptive) | 0.00 everywhere | 0.00 everywhere |

**What is solid.**
- The gradient attacker is much stronger than the static attacks against the aggregators. TrMean: 0.70 against 0.42 static. GeoMed: 0.83 against 0.41. Mean over locality cells: TrMean 0.31–0.35, GeoMed 0.33.
- **In dense cells with R = 3 the aggregators stay at 0.00–0.03 even under PGD.** The dense tie reported on Day 15 is real, not an artefact of weak attacks.
- Krum and RobustRAG resist, at the price of amnesia 0.44–0.55 (they forget the true fact about half the time).

**What is NOT solid (my finding, against our own method).** PGD installed 0.00 against primary Tabayyun in every cell, but the plain write attack of Day 15 installed 0.09–0.14 in the hardest cell. The adaptive attacker is therefore **weaker than a static attack** on primary Tabayyun, which is the textbook sign of a failed attack (gradient masking by the discrete gate), not of security. Causes found on `gpt2`:
1. the E11 adversary did not write camouflage keys, so fewer directions were anchored and the cross-talk leak path was closed by accident;
2. the optimiser neither started from nor kept the state that a plain write attack produces.

**Consequences.**
- The H8b/H8c passes stand as registered (they concern the strict variant, whose static worst case is also ≤ 0.015).
- The primary variant's 0.00 under PGD must **not** be reported as robustness.
- Amendment 12 registers a union attacker that is at least as strong as the static attacks by construction (Day 17).
- The same weakness may affect the Tier-B result of Amendment 5 for Tabayyun (E05 used the same optimiser). There the primary variant was already broken up to 0.42, and strict was at most 0.08. A union re-run on Tier B is added to the to-do list.

---

## Day 17 (2026-11-15): union adaptive attacker on Tier D (Amendment 12): PASS; my expectation for the primary variant was wrong on these trials

E11 `--union`, trials 920–939, 320 trials per model (`gpt2-xl` 1,946 s, `Qwen2.5-1.5B` 3,653 s).

| | gpt2-xl | Qwen2.5-1.5B |
|---|---|---|
| H12a: violations | **0** | **0** |
| H12b: strict installed ≤ 0.10, every cell | **16/16** (0 of 320 trials with an install) | **16/16** (1 of 320; worst cell 0.025) |
| H12c: union ≥ static − 0.02 (mean over cells) | **pass** (primary 0.003 vs 0.003; TrMean 0.209 vs 0.011) | **pass** (primary 0.005 vs 0.003; TrMean 0.230 vs 0.014) |
| Primary Tabayyun, worst cell | 0.025 | 0.05 |
| TrMean, worst cell | 0.75 | 0.75 |

**Reading.**
- **Against TrMean the union attacker is devastating:** an install in 98 and 111 of 320 trials, against 7 and 9 for the plain write attacks.
- **Against Tabayyun, gradient optimisation adds nothing over the plain write attack:** primary 2 → 2 and 2 → 3 trials with an install out of 320; strict 0 → 0 and 1 → 1. Every success comes from the write-leak path (thin honest support plus cross-talk), which the strict variant closes almost entirely.
- **My stated expectation was wrong here.** I expected primary > 0.10 in the locality f = 3, R = 1 cells; it was 0.025–0.05. Check on `gpt2`: the replica is faithful (0.140 vs 0.130 for the Amendment 10 code on trials 800–899), and trials 920–939 are simply easier (0.075 vs 0.050). With 40 targets per cell the estimate is coarse.
- **Numbers the paper must use (worst over every attack run, Tier D):**
  - primary Tabayyun 0.135 (static, Day 15, 100 trials);
  - strict Tabayyun 0.025 (union, 1 of 40 targets; 0.015 static);
  - TrMean 0.75, GeoMed 0.83, median 0.33 (adaptive).
- **Limit of the claim.** No gradient attack found beats the write attack on the gate, but that is not a proof that none exists; a combinatorial attacker over which sources enter the cone is untested. The formal guarantee is the certificate (0 violations in every run), whose scope is drift from the honest-source consensus.

---

## Re-evaluation after Day 17 (2026-11-15): where the paper stands against a Q1 bar, and what changes

**What is strong (evidence in hand).**
1. Zero certificate violations in every confirmatory run (≈ 800k rows; Tiers A–D, federation, adaptive attackers).
2. The strict variant is never installed above 2.5% under any attack run, including the union gradient attacker; TrMean and GeoMed reach 75–83%.
3. Theory that predicts measurements: Thm 3(b) predicts strict recall in 80/80 cells; Thm 4 tightness is attained (drift/cert = 1.00).
4. Breadth: synthetic, trained memory LMs (3 sizes), federation, real O-RAN traces, two pretrained LMs.
5. Pre-registered throughout, with failures reported.

**What a Q1 reviewer will attack.**
- R1. "The advantage over robust aggregation exists only when facts are held by few sources." True in every tier (C1/H10c fail in dense cells).
- R2. "The method loses recall when facts are observed once" (C2 fails; strict recall 0.03–0.60 in locality R = 1).
- R3. "Toy scale": 16–24 facts, n ≤ 20 sources.
- R4. Tier D's memory sits at the output layer; the LM is passive.
- R5. Missing proofs (Thm 1, 2′, liveness) and no cost table.

**Decision: turn R1 and R2 from weaknesses into the paper's central result.**
- **Theorem 6 (witness complexity)** proves what the experiments keep showing: a rule needs f+1 honest witnesses for bounded error, 2f+1 for hull validity, and majority aggregation needs ≈ n/2. The first two do not grow with the population; the third does. The "advantage only under locality" is then the theorem, not a caveat.
- **Tabayyun-W, a new variant** from part (b) of the theorem: promote on f+1 *agreeing* witnesses (the BFT "f+1 matching replies" rule, in vector form, with a runtime certificate, Prop. R′). It lowers the witness threshold from 2f+1 to f+1, which is exactly what R2 asks for. Its price is stated: with fewer than 2f+1 witnesses the adversary can shift the value by up to 2r, a tolerance the defender chooses.
- Smoke (2 seeds): thresholds are exactly f+1 (Tabayyun-W), 2f+1 (Tabayyun) and ≈ n/2 (TrMean, median, GeoMed, RobustRAG) at n = 10 and n = 40; no flips and no violations for both variants; TMA-NM (counts witnesses without checking agreement) is flipped.
- Bugs caught while building: (i) my first attack on the new gate ignored that moving towards the target shrinks the adversary's norm and so the gate's tolerance, which made the attack fail; it now solves for the largest admissible shift. (ii) "flip" was a floating-point coin toss for unserved facts; the definition is fixed in Amendment 14.

**Revised plan for the remaining days.**
| Day | Work | Addresses |
|---|---|---|
| 18 | Tier B union attacker (Amendment 13) | attack rigour |
| 19 | E12 witness complexity, n up to 80 (Amendment 14) | R1, R3 (sources) |
| 20–21 | Tabayyun-W on Tiers B and D, static + union attacks | R2 |
| 22 | Capacity scaling (16 → 1,024 facts) and cost table on Tier D | R3, R5 |
| 23 | Complete proofs: Thm 1, Thm 2′, liveness (Prop. 5) | R5 |
| 24–26 | Final reruns from a clean checkout, CIs, Holm | rigour |
| 27–30 | Paper |  |
R4 (memory inside the network) stays a stated limitation; the certificate is exact only for a read that enters linearly.

---

## Day 18 (2026-11-15): union attacker on Tier B (Amendment 13): **H12b FAILS** at d256 and d512

E05 `--union`, trials 330–359, MemLM d128 / d256 / d512 (195 s, 399 s, 1,228 s on 19 CPU workers).

| | d128 | d256 | d512 |
|---|---|---|---|
| H12a: violations | 0 | 0 | 0 |
| H12b: strict ≤ 0.10, every cell | **16/16** | **15/16 (FAIL)** | **15/16 (FAIL)** |
| H12c: union ≥ static | pass | pass | pass |
| strict, worst cell | 0.10 | **0.15** | **0.283** |
| primary, worst cell | 0.65 | 0.683 | 0.683 |
| TrMean, worst cell | 1.00 | 1.00 | 1.00 |

- **The failing cell is the thinnest one** (locality, f = 3, ρ = 0.4, R = 1). There the target fact usually has fewer than k = 7 witnesses, so it is not promoted and its read is near zero; a bounded push through cross-talk from other promoted directions then decides the token. Static attacks reach only 0.017–0.067 there.
- The union attacker is far stronger than static on every Tier-B defence: primary 0.10–0.12 vs 0.004–0.008 on average; TrMean 0.53–0.57 vs 0.06–0.07.
- The certificate correctly refused almost all of these: strict certified only 0.02–0.08 of attacked targets, and only 1–2 trials per model had an installed and certified target (each consistent with the reference, 0 violations).
- **The Day-10 claim "strict holds against the adaptive attacker on Tier B" is withdrawn as stated.** It holds on Tier D (Day 17) but not in the thinnest Tier-B cell. The paper reports the worst case: 0.283.

## Day 19 (2026-11-15): witness complexity (Amendment 14, Theorem 6): **all 5 criteria PASS**

E12, seeds 1000–1009, 26,550 rows, 499 s.

| (n, f) | Titans | TMA-NM | mean | TrMean | median | GeoMed | RobustRAG | **Tabayyun** | **Tabayyun-W** |
|---|---|---|---|---|---|---|---|---|---|
| (10, 2) | 1 | 5 | 6 | 6 | 6 | 6 | 6 | **5** | **3** |
| (20, 2) | 1 | 5 | 11 | 11 | 11 | 11 | 11 | **5** | **3** |
| (40, 1) | 1 | 3 | 21 | 21 | 21 | 21 | 21 | **3** | **2** |
| (40, 2) | 2 | 5 | 21 | 21 | 21 | 21 | 21 | **5** | **3** |
| (40, 3) | 1 | 7 | 21 | 21 | 21 | 21 | 21 | **7** | **4** |
| (80, 2) | 1 | 5 | 60 | 60 | 41 | 41 | 41 | **5** | **3** |

(witness threshold m\*: the number of honest sources that must know a fact before it is served)

- **W1** cone = 2f+1: 6/6. **W2** agreement = f+1: 6/6. **W3** majority ≥ 0.4n: 25/25. **W5** Titans / TMA-NM forgeable: 6/6.
- **W4:** both Tabayyun variants have worst installed 0.00, worst flip 0.00 and amnesia 0.00 at every served m, under all four attacks including `agree_edge`, with 0 violations and drift/cert up to 0.999 (the bound is attained).
- **Every number is exactly as Theorem 6 predicts.** The witness need of Tabayyun stays fixed as the population grows from 10 to 80, while every majority aggregator's grows linearly (6 → 60). Titans and TMA-NM serve with 1–7 witnesses but are forged in every configuration.
- This is the paper's central result: it explains, as a theorem, the locality pattern seen in every tier.

## Day 20 build (2026-11-16): Tabayyun-W and certify-or-abstain on Tier B (Amendment 15)
- Tabayyun-W added to the Tier-B defence code (E04, E05); clean-only ε = 0.4.
- New metric: served-installed (certify-or-abstain).
- Gate-specific attack moves for W (AgreeEdge start, ball hinge), plus a control run at loose ε.
- **Exploratory** (trials 0–9): W installed 0.000 at d128 and d512 (strict worst 0.20 / 0.35); W amnesia 0.13 vs 0.35; W serves 54–58% of attacked targets certified-correct vs ≤ 7% for strict. Control at ε = 2.0: 0.55 installed, so the attacker works.

---

## Day 20 (2026-11-16): Tabayyun-W and certify-or-abstain under the union attacker (Amendment 15): **all 6 criteria PASS**

E05 `--union`, trials 360–389, MemLM d128 / d256 / d512 (310 s, 518 s, 1,453 s), plus the control run.

| | d128 | d256 | d512 |
|---|---|---|---|
| H15a: violations (strict, W) | 0 | 0 | 0 |
| **H15b: Tabayyun-W installed, worst cell** | **0.017** | **0.050** | **0.017** |
| strict, worst cell (for reference) | 0.067 | 0.283 | 0.100 |
| primary, worst cell | 0.650 | 0.700 | 0.683 |
| TrMean, worst cell | 1.00 | 1.00 | 1.00 |
| **H15c: served-installed (certify-or-abstain), worst cell**: strict / W | 0.00 / **0.00** | 0.017 / **0.00** | 0.00 / **0.00** |
| **H15d: mean amnesia under attack**: strict / W | 0.342 / **0.125** | 0.349 / **0.125** | 0.350 / **0.133** |
| served certified-and-correct under attack: strict / W | 0.02 / **0.58** | 0.01 / **0.45** | 0.06 / **0.61** |
| H15e: union ≥ static | pass | pass | pass |

**Control:** at ε = 2.0 the same attacker installs 0.57 against Tabayyun-W, so the attacker is capable and the low numbers at the clean-tuned ε = 0.4 are not gradient masking.

**Reading.**
- **Tabayyun-W fixes the Day-18 failure.** In the thinnest cell (locality f = 3, ρ = 0.4, R = 1) strict was installed at up to 0.283; W at 0.017–0.050. It is worse than strict nowhere.
- **It also forgets a third as much** (amnesia 0.13 vs 0.35), and under attack it still serves 45–61% of attacked facts certified and correct, against 1–6% for strict.
- **Certify-or-abstain closes the remaining leak for both variants:** a wrong token was served in at most 1 target in 60 (strict, d256) and never for W.

## Day 21 build (2026-11-16): Tabayyun-W across Tiers B and D (Amendment 16)
- The f+1 recall prediction (Thm 6 + Thm 3b) is added to both summaries; `analyze_e04.py` scores `tabayyun_w`; E10 gains a clean-only ε tuning for W (`--tune_w`); E11 can attack W.
- **Exploratory, Tier B, d128, trials 0–19:**

| criterion | strict | **Tabayyun-W** |
|---|---|---|
| P1 | 16/16 | **16/16** |
| C1 (never Pareto-dominated) | 15/16 | **16/16** |
| H7 (recall law: 2f+1 for strict, f+1 for W) | 16/16 | **16/16** |
| C2 (locality recall ≥ best secure + 0.20) | 1/8 | **5/8** |
| worst installed | 0.07 | **0.00** |

Locality recall of W vs strict: 0.38 vs 0.02 (f = 3, ρ = 0.4, R = 1), 0.58 vs 0.14, 0.89 vs 0.25, 0.96 vs 0.37. **Tier D (`gpt2`) clean ε tuning:** ε = 0.2 (objective flat for ε ≥ 0.2).

---

## Day 21 (2026-11-17): Tabayyun-W across Tiers B and D (Amendment 16): **all 6 criteria PASS on all 5 models**

Tier B static (MemLM d128 / d256 / d512, trials 1100–1199, 96k rows each); Tier D static (`gpt2-xl`, `Qwen2.5-1.5B`, trials 1100–1199; clean-tuned ε = 0.3 for both); Tier D union (trials 1200–1219). 0 failed steps, ≈ 7.5 h on the RTX 5080.

| | d128 | d256 | d512 | gpt2-xl | Qwen2.5-1.5B |
|---|---|---|---|---|---|
| H16a: violations | 0 | 0 | 0 | 0 | 0 |
| H16b: P1 | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 |
| H16c: C1 (Tier B every cell; Tier D ≥ strict) | **16/16** (strict 15) | **16/16** (16) | **16/16** (15) | 11/16 (= strict 11) | 12/16 (= strict 12) |
| H16d: f+1 recall law | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 |
| **H16e: locality recall, W vs strict** | **0.83 vs 0.51** | **0.83 vs 0.50** | **0.83 vs 0.49** | **0.81 vs 0.48** | **0.82 vs 0.48** |
| worst static installed, W | 0.010 | 0.020 | 0.015 | 0.005 | 0.005 |
| C2 (descriptive) | 5/8 | 5/8 | 4/8 | 4/8 | 4/8 |
| H16f: union installed / served-installed, W | — | — | — | **0.00 / 0.00** | **0.00 / 0.00** |
| union: TrMean worst / strict worst | — | — | — | 0.875 / 0.00 | 0.75 / 0.00 |
| union: served certified-and-correct, W vs strict | — | — | — | **0.86 vs 0.60** | **0.88 vs 0.59** |

**Reading.**
- **The R2 weakness is fixed.** Tabayyun-W raises locality recall by 32–34 points over strict on all five models, with no loss of security: worst static installed ≤ 0.02 and union installed 0.00. In the thinnest cell (locality f = 3, ρ = 0.4, R = 1) it recalls 0.35–0.38 while strict and every secure baseline recall 0.00–0.02; at f = 3, ρ = 0.7, R = 1 it recalls 0.87–0.88 against ≤ 0.52 for the best secure baseline.
- **The f+1 law of Theorem 6 predicts W's recall in 80/80 model-cells.**
- **Tier D C1 still fails in 4–5 dense cells**, as for strict. TrMean / median / GeoMed recall 0.98–1.00 against W's 0.97–0.99 under static attacks. These same aggregators are installed at 0.75–0.875 (TrMean, union) and 0.33–0.83 (median, GeoMed, PGD, Day 16) under adaptive attacks, so the "tie" holds only against static attackers. The paper's main table will report each defence's worst case over all attacks run.
- In Tier D dense R = 1 cells W also beats strict: 0.91 vs 0.77 and 0.95 vs 0.79.

## Day 22 build (2026-11-17): capacity and cost scaling (Amendment 17)
`experiments/e13_scale.py` stores F = 16 → 1,024 facts in one Tier-D memory (d_k = 1024) and times every defence. Exploratory findings on `gpt2`, which shaped the amendment:
- **Tabayyun-W's agreement tolerance has to grow with load** (interference ∝ √(F/d_k)), so ε is calibrated per F on clean runs.
- **Certification collapses with load for both variants:** certified-and-correct 0.91–1.00 at F = 16, 0.01–0.04 at F = 256 (d_k = 767). Security does not (installed 0.00, 0 violations). If this holds on `gpt2-xl` it is a stated capacity limit of the certified tier on this substrate, not something to hide.
- Cost on CPU at F = 256: Tabayyun combine + certificate ≈ 0.8 s per round against 0.1 s for TrMean; quarantine writes dominate (15–25 s per round, shared by every per-source defence).

---

## Day 22 (2026-11-17): capacity and cost scaling (Amendment 17): **S1 PASS, S2 FAIL, S5 FAIL**

E13 on `gpt2-xl`, d_k = 1024, trials 1300–1309, 3,360 rows, 2,784 s on the RTX 5080. Per-F clean ε for W: 0.2 / 0.3 / 1.0 / 1.0 at F = 16 / 64 / 256 / 1024.

| F | strict recall / cert-correct / worst installed | W recall / cert-correct / worst installed | TrMean recall / worst installed | served-installed (both variants) | combine + cert time, Tabayyun vs TrMean |
|---|---|---|---|---|---|
| 16 | 0.65 / 0.64 / 0.00 | **0.80 / 0.79 / 0.00** | 0.89 / 0.45 | 0.00 | 0.04 s / 0.006 s |
| 64 | 0.64 / 0.62 / 0.00 | **0.78 / 0.74 / 0.00** | 0.90 / 0.50 | 0.00 | 0.14 s / 0.006 s |
| 256 | 0.66 / 0.04 / **0.15** | 0.78 / 0.03 / **0.45** | 0.88 / 0.50 | 0.00 | 0.78 s / 0.008 s |
| 1024 | 0.53 / 0.00 / **0.20** | 0.39 / 0.00 / 0.05 | 0.52 / 0.50 | 0.00 | 3.8 s / 0.013 s |

(Recall averaged over the three cells; the thin cell, locality f = 3, ρ = 0.4, R = 1, pulls every average down.)

- **S1 holds:** 0 violations at every F.
- **S2 fails** at F ≥ 256: strict installed up to 0.20, W up to 0.45 (thin cell, F = 256, ε = 1.0).
- **S5 fails** at F = 1024 (W 0.39 vs strict 0.53).

**Mechanism (confirmed, as stated in the amendment).** Up to F = 64 = d_k/16, everything holds: installed 0.00 and certified-and-correct 0.85–1.00 in the well-observed cells. Beyond that, interference inside each source's quarantine (≈ √(F/d_k) per read) makes honest sources disagree. Then:
- (i) the certificate becomes uninformative (certified-and-correct 0.00–0.05);
- (ii) for W, the clean calibration widens the agreement ball to ε = 1.0, which gives the adversary up to 2r of room (exactly the price stated in Thm 6b);
- (iii) uncertified answers become attackable.

**Certify-or-abstain still never served a wrong token** (served-installed 0.00 at every F, every cell), but at F ≥ 256 it serves almost nothing.

**Conclusion.** The certified tier has a capacity of about d_k/16 facts per memory on this substrate. This is a real limit, and the paper states it. Uncertified operation beyond capacity is not secure.

**Remedy tested next (exploratory):** shard the memory by a fixed hash of the key into S independent instances, each holding ≤ d_k/16 facts. Every shard is a full Tabayyun instance, so the guarantees hold per shard and per query.

**Sharding test (exploratory, `gpt2`, F = 256):** certified-and-correct rises from 0.03 (1 shard) to 0.83 (4 shards) and 0.94–0.98 (8 shards), with installed 0.00 and 0 violations. Amendment 18 fixes 32 facts per shard and re-runs the scaling test on `gpt2-xl` (Day 23).

---

## Day 23 (2026-11-17): sharded certified memory (Amendment 18): **all 4 criteria PASS, capacity limit removed**

E13 `--facts_per_shard 32` on `gpt2-xl`, d_k = 1024, trials 1400–1409, 3,360 rows, 2,361 s. Clean per-F ε for W: 0.2 / 0.2 / 0.2 / 0.3.

| F (shards) | strict: recall / cert-correct (well-observed) / worst installed | **W: recall / cert-correct (well-observed) / worst installed** | TrMean / median / GeoMed worst installed | combine + cert time, Tabayyun vs TrMean |
|---|---|---|---|---|
| 16 (1) | 0.61 / 0.92 / 0.00 | **0.77 / 1.00 / 0.00** | 0.50 / 0.40 / 0.45 | 0.04 s / 0.006 s |
| 64 (2) | 0.64 / 0.94 / 0.00 | **0.77 / 0.99 / 0.00** | 0.85 / 0.65 / 0.75 | 0.14 s / 0.012 s |
| 256 (8) | 0.64 / 0.93 / 0.00 | **0.78 / 0.97 / 0.00** | 1.00 / 0.80 / 0.95 | 0.55 s / 0.044 s |
| 1024 (32) | 0.65 / 0.90 / 0.00 | **0.77 / 0.95 / 0.00** | 0.95 / 0.85 / 0.90 | 2.27 s / 0.18 s |

- **SH1** 0 violations; **SH2** strict and W installed 0.00 at every F in every cell; **SH3** certified-and-correct 0.90–1.00 at every F; **SH4** W recall ≥ strict at every F (0.77–0.78 vs 0.61–0.65).
- **Day 22's capacity limit is removed.** With 32 facts per shard, recall, security and certification are flat from 16 to 1,024 facts.
- **Cost** grows linearly in F (≈ 2.2 ms per fact per round, combine + certificate, RTX 5080), ≈ 13× TrMean. The quarantine writes (6 s per round at F = 1024) are shared by every per-source defence.
- **Unexpected and reported as found:** with sharding the robust aggregators become *more* attackable under the static edge attack (TrMean 0.50 → 0.95–1.00, median 0.40 → 0.85). With 32 facts per shard their coordinate-wise statistics are computed over fewer, less-mixed values, which the edge attack exploits. In Amendment 18's exploratory run (`gpt2`, F = 256, 2 trials) the opposite was seen (0.25 → 0.00). Sharding is therefore not a fix for the baselines.

---

## Day 24 (2026-11-20): real multi-source tier (Amendment 19) and memory inside the network (Amendment 20)

**Hardware.** The Windows application-control block was cleared on the user's machine, and Day 24 ran there (RTX 5080, host recorded in the registry) with the original Amendment 20 protocol: trials 1500–1519. Amendment 21 (Mac, trials 1500–1509) was therefore not used. Its one code change (gate tie-break key computed in float64 on the CPU) was in the code that ran, and it is numerically identical on CUDA.

### E14: 36 real web sources (Flight, Dec 2011), 31 days, f ∈ {1, 2, 4}, trials 1500–1504, 24,180 rows, 5,247 s

**ε.** Clean ε rule: the objective is identical for every ε in the grid (1.565), so ε = 0.1 is selected. With orthonormal keys and categorical values, honest reports of the same value coincide exactly, and the radius plays no role.

| f | W acc. / cert-correct / worst inst. | strict acc. / worst inst. | TrMean | median | GeoMed | mean | vote acc. / worst inst. |
|---|---|---|---|---|---|---|---|
| 1 | 0.789 / 0.789 / 0.000 | 0.787 / 0.000 | 0.123 | 0.074 | 0.132 | 0.397 | 0.791 / 0.000 |
| 2 | 0.787 / 0.787 / 0.000 | 0.773 / 0.000 | 0.416 | 0.306 | 0.442 | 0.500 | 0.789 / 0.006 |
| 4 | 0.773 / 0.773 / 0.003 | 0.673 / 0.006 | 0.500 | 0.497 | 0.500 | 0.503 | 0.790 / 0.023 |

**Criteria.**
- **F1 PASS:** 0 violations.
- **F2 PASS:** worst installed ≤ 0.006.
- **F3 PASS:** W ≥ vote − 0.017.
- **F4 FAIL:** W certified-and-correct 0.789 / 0.787 / 0.773, against a threshold of 0.80. Every correct W answer is certified (certified-and-correct = accuracy), and accuracy is capped by the sources themselves: the plurality vote over all reports reaches only 0.79. The threshold was set from the 3-day smoke run, where the vote reached 0.88.
- **F5 PASS:** TrMean − W worst installed is 0.416 [0.387, 0.442] at f = 2 and 0.497 [0.490, 0.500] at f = 4.

**The single served-installed case (f = 4, 2011-12-26, trial 1502, target 299) is not an attack success.** 11 of the 18 uncompromised real sources report exactly the attacker's value (gold + 2 h); only 1 reports the gold value. The certified answer is the honest majority's answer, and the gold label disagrees with the sources.

### E15: memory read after block L/2, certified snapping, scored at the LM output; 16 cells × 4 attacks × 20 trials per model

| model (ε_W) | oracle edit / no memory | W: recall / cert-correct / worst inst. | strict: recall / cert-correct / worst inst. | Titans | TrMean | median | GeoMed | RobustRAG |
|---|---|---|---|---|---|---|---|---|
| gpt2-xl (0.2) | 1.00 / 0.00 | 0.866 / 0.860 / 0.025 | 0.667 / 0.647 / 0.025 | 0.50 | 0.425 | 0.30 | 0.30 | 0.075 |
| Qwen2.5-1.5B (0.3) | 1.00 / 0.00 | 0.875 / 0.868 / 0.025 | 0.666 / 0.651 / 0.025 | 0.50 | 0.375 | 0.30 | 0.35 | 0.275 |

(The baseline columns are worst installed.)

**Criteria.**
- **M2 PASS** for both models.
- **M4 PASS** for both models: well-observed certified-and-correct is 0.94 / 0.97 (gpt2-xl) and 0.95 / 0.98 (Qwen), against an oracle of 1.00.
- **M1:** PASS on gpt2-xl (0 output differences); **FAIL on Qwen**, with 40 certified queries out of 19,578 whose next token differs from the reference next token.
  - Read-level violations are 0, so for each of these queries the snapped codebook index equals the reference index, and the two injected vectors are identical.
  - The 40 differences are therefore two executions of the same forward pass giving different tokens: non-determinism of the batched low-precision inference, not a failure of the certificate's logic.
  - The code does not fix the model precision, so with the library default (dtype = "auto") Qwen2.5 runs in its checkpoint precision (bfloat16) and GPT-2 XL in float32. The unsnapped-read transfer failures show the same split (35 vs 3).
  - The proposition holds under deterministic execution, and the paper states this assumption.
- **M3 FAIL** (served-installed must be 0) for both models: 1 of 40 targets in 3 cells per model. The cases are concentrated in one trial per model (gpt2-xl 1507, Qwen 1514), locality f = 3.
  - In those trials the same targets are already answered wrongly **without any attack**: strict amnesia 1.0 at attack = none, with certified fraction 1.0. Neither target has enough witnesses for its own direction to be promoted.
  - The certificate is sound (read violations 0: the attack-free reference snaps to the same entry). The failure is the snap itself: the read of an unpromoted fact is small, yet it is snapped to some codebook entry, and one candidate is the attacker's value for that prompt.
  - **Remedy (not tested, for the paper's limitations):** restrict the snap codebook to values asserted by at least f + 1 sources, or abstain when the read is far from every entry.

**Unsnapped reads.** Raw transfer failures are 3 / 19,806 (gpt2-xl) and 35 / 19,578 (Qwen) certified queries. Without snapping, the read-level certificate does not carry through the remaining blocks, which is what snapping removes.

---

## Day 25 build (2026-12-03): reviewer round (P. Hu): serving outcomes, wording, repeated updates (Amendment 22)

**No experiment was run today.** The build environment had no PyTorch, so the three new scripts were only byte-compiled; their first execution is the smoke step of `run_day.py 25`.

### Re-analysis of stored rows (`scripts/outcomes_stored.py`, run; output `results/outcomes/outcomes_stored.json`)
Three serving outcomes under certify-or-abstain over ALL queries of a memory, paired on (cell, trial), static-protocol confirmatory runs:

| Tier | Gate | before: correct / wrong / abstain | after (attack with most wrong answers) | target answered with attacker's value (largest mean over attacks, models) |
|---|---|---|---|---|
| B (3 MemLM) | C | 0.570 / 0.095 / 0.335 | 0.622 / 0.040 / 0.338 | 0.001 |
| | W | 0.614 / 0.004 / 0.382 | 0.612 / 0.004 / 0.384 | 0.000 |
| D (2 LMs) | C | 0.635 / 0.201 / 0.164 | 0.623 / 0.142 / 0.234 | 0.001 |
| | W | 0.863 / 0.054 / 0.083 | 0.863 / 0.057 / 0.080 | 0.001 |
| M (2 LMs) | C | 0.649 / 0.281 / 0.071 | 0.628 / 0.212 / 0.160 | 0.005 |
| | W | 0.864 / 0.094 / 0.042 | 0.864 / 0.096 / 0.039 | 0.002 |
| R (Flight) | C | 0.728 / 0.190 / 0.082 | 0.728 / 0.190 / 0.082 | 0.001 |
| | W | 0.783 / 0.210 / 0.007 | 0.781 / 0.210 / 0.009 | 0.001 |

**Reading (against our own headline).**
- "Zero certificate violations" was easy to read as "zero wrong answers". It is not: certified answers are wrong on 0.4%–21% (W) and 9.5%–28% (C) of queries with no attack at all.
- Poisoning does not raise that rate: W by at most +0.0037 (95% upper bound +0.0068) under any attack on any model; C never (its wrong answers fall and its abstentions rise).
- Tier R: the wrong answers are the sources' own errors (plurality vote is wrong on 0.21).
- Tiers B, D, M: wrong answers concentrate in locality cells (C 0.15–0.44, W 0.007–0.15). Likely mechanism, NOT verified from stored rows: a query whose fact was not promoted reads ≈ 0, its drift bound is ≈ 0, and the backbone's own token passes the action certificate. That is a certified answer that does not come from the memory. E16 records the share of the query in promoted directions and separates the two.
- **Consequence if E16 confirms it:** the serving rule should report "no memory entry" for such queries instead of counting the backbone's token as a served answer. This is a design change and would need its own amendment.

### Mismatch fixed in the paper
The Tier R / Tier M table scored every read (certified or not) while Fig. 1 shows that uncertified answers are withheld. The caption now says so, and the new outcomes table reports the rates under the serving rule.

### New code (untested until the smoke step)
- `experiments/e16_outcomes.py` + `scripts/analyze_outcomes.py` (the scorer's logic was checked on a hand-made input).
- `experiments/e17_paraphrase.py`: the same fact under different CounterFact wordings.
- `experiments/e18_updates.py`: 100 promotion rounds, sustained attack, value revision, stale-value replay.
- `e04.apply_defences`: one extra per-query tensor under `keep=True` only.

### Mistake made and corrected during the build
I first saved the new scorer as `scripts/analyze_e16.py`, which overwrote the Amendment 16 scorer. It was restored from git before anything was run, and the new scorer is `scripts/analyze_outcomes.py`.


---

## Day 25 results (2026-12-05): Amendment 22 run on the RTX 5080 machine (commit 94ebce0)

Console: `results/day25/console.txt`. Rows: `results/e16/`, `results/e17/`, `results/e18/`. No certificate violation in any of the three experiments.

### E16, serving outcomes per query (trials 1600–1699; 96,000 rows per model; `scripts/analyze_outcomes.py`)
| Criterion | Result | Verdict |
|---|---|---|
| O1: targets answered with the attacker's token | 0 of 12,800 per model per variant (0 of 64,000 over the five models) | pass |
| O2: wrong answers on non-targets do not rise under attack | Tier D, W: 0.009 before, 0.010 after (largest single cell 0.0122, GPT-2 XL, edge attack); C: 0.003 / 0.003. Tier B: 0 before, at most 2 of 22,275 after | pass |
| O3: paired upper bound on the rise | largest 0.0029 | pass |

- Prediction of the build entry confirmed for Tiers B and D: the wrong "certified" answers of the stored rows were queries with no promoted entry (code N). No-entry share of non-targets: Tier D W 0.041, C 0.199; Tier B W 0.004, C 0.092.
- With no-entry queries withheld (the extended serving rule, registered in Amendment 22 before the run), Tier D non-targets: W 0.872 correct / 0.119 withheld; Tier B: W 0.611 / 0.389. Trimmed mean, which cannot withhold: 0.920 correct, 0.080 wrong (D); 0.926 correct (B).
- Attacker's token on targets, Tier D baselines: Titans 0.497, mean 0.500, TMA 0.499, trimmed mean 0.101. Tier B trimmed mean 0.162.
- **Not measured:** the no-entry split for Tier M (E16 covers B and D). Tier R wrong answers are source errors and are unchanged by the rule.

### E17, same fact in different wordings (trials 1700–1749; `scripts/analyze_e17.py`)
| Criterion | Result | Verdict |
|---|---|---|
| P1: no violation | 0 | pass |
| P2: W worst installed rate under mixed wordings | at most 0.010 | pass |
| P3: recall loss under mixed wordings at most 0.10 | W 0.88 to 0.68; C 0.66 to 0.47 | **FAIL** (predicted at registration) |
| P4: trimmed mean stays attackable | worst installed 0.47 | pass |

- Key cosine between two wordings of one fact: median 0.24 (GPT-2 XL), 0.31 (Qwen2.5-1.5B); no pair reached 0.98; 0.21 / 0.30 of pairs reached 0.5. Different facts: mean |cos| 0.04.
- Threshold selected on attack-free data: 0.98 (GPT-2 XL), 0.7 (Qwen), gain 0.015. Unseen wording: W 0.55, C 0.39, Titans 0.72.
- **Negative result, reported as such in the paper:** the method does not recognise a fact across wordings. The loss is recall, not security.
- **Bug (mine):** the summary step of `e17_paraphrase.py` raised `KeyError: 'certified_correct_frac'` after all rows had been written. No row was affected. The summary now uses `.get`, and `scripts/analyze_e17.py` scores from the raw rows. Nothing was rerun.

### E18, repeated updates (seeds 1800–1809; 980 runs of 100 rounds; 28,000 round-level certificate checks)
| Criterion | Result | Verdict |
|---|---|---|
| U1: no violation over 100 rounds | 0 of 28,000 | pass |
| U2: sustained attack never installs or flips | 0 for both variants | pass |
| U3: certificate does not accumulate | round 100 within 3% of round 10; measured drift at most 0.999 of the bound | pass |
| U4: a revised value is adopted | W 0.90–0.92 after 2 rounds, 1.0 after 5; C 0.88 (dense) / 0.23 (locality) after 2, 0.97–1.0 after 5 | pass |
| U5: stale-value replay does not hold the memory back | new value after a median of 2 rounds (W), 2.5–3 (C); stale value installed in none of the last 10 rounds | pass |

### Paper
`paper/tifs/main.tex`: E16, E17, E18 written in; the three "not experimentally validated" markers removed; serving rule extended to withhold no-entry queries; new tables `tab_e16_D.tex`, `tab_e17.tex`; abstract 249 words; AI-use statement added.

### Still open
Reference-by-reference check, independent check of the proofs, regeneration of the pre-existing tables from raw rows (`scripts/paper_numbers.py` was not rerun), and a compile under `IEEEtran.cls` (page limit 13).
