"""Cross-platform day runner (Windows PowerShell, Linux, macOS).

Usage:
    python scripts/run_day.py 1            # device defaults to cuda if available
    python scripts/run_day.py 2 --device cpu

Every command's output is saved to results/dayNN/console.txt (committed),
so the run can be reviewed from GitHub.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
AMEND2_DEFS = ("titans,titans_clip,miras_yaad,agg_mean,agg_trmean,agg_median,agg_krum,agg_geomed,agg_cclip,"
               "agg_median_anc,agg_krum_anc,smsr,robustrag,tma_corr,tabayyun_anchored2")
AMEND2_BASE = ("agg_mean,agg_trmean,agg_median,agg_krum,agg_geomed,agg_cclip,agg_median_anc,agg_krum_anc,"
               "smsr,robustrag,tma_corr,miras_yaad,titans_clip")
AMEND1_DEFS = ("titans,titans_clip,titans_ttl,agg_mean,agg_trmean,agg_median,agg_krum,agg_geomed,agg_cclip,"
               "agg_median_anc,agg_trmean_anc,agg_krum_anc,tab_nocorr,tabayyun,tabayyun_anchored,"
               "tabayyun_anchored2,tabayyun_anchored2_add")


def plan(day: int, dev: str) -> list[list[str]]:
    days = {
        1: [[PY, "scripts/check_gpu.py"],
            [PY, "experiments/e01_persistence.py", "--smoke", "--device", dev],
            [PY, "experiments/e02_synthetic_defence.py", "--smoke", "--device", dev]],
        2: [[PY, "experiments/e01_persistence.py", "--device", dev, "--seeds", "5"]],
        3: [[PY, "experiments/e01_persistence.py", "--device", dev, "--part", "halflife",
             "--kinds", "mlp", "--streams", "random", "--tag", "mlp_random"],
            [PY, "experiments/e01_persistence.py", "--device", dev, "--part", "halflife",
             "--kinds", "linear", "--streams", "orthogonal", "--tag", "linear_orth"],
            [PY, "experiments/e01_persistence.py", "--device", dev, "--part", "rayn", "--seeds", "10"]],
        # E02 runs on CPU workers (tiny per-step ops are faster on CPU than on the GPU)
        4: [[PY, "experiments/e02_synthetic_defence.py", "--seeds", "10", "--seed_offset", "100",
             "--n", "10", "--support", "all", "--tag", "dense"],
            [PY, "experiments/e02_synthetic_defence.py", "--seeds", "10", "--seed_offset", "100",
             "--n", "20", "--support", "minority", "--fracs", "0.1,0.15", "--tag", "locality"]],
        # Amendment 1: confirmatory test of anchored2 + H7 + fairness (A11) + A3 on fresh seeds 110-119
        5: [[PY, "experiments/e02_synthetic_defence.py", "--seeds", "10", "--seed_offset", "110",
             "--n", "10", "--support", "all", "--tag", "dense_amend1", "--defences", AMEND1_DEFS],
            [PY, "experiments/e02_synthetic_defence.py", "--seeds", "10", "--seed_offset", "110",
             "--n", "20", "--support", "minority", "--fracs", "0.1,0.15", "--tag", "locality_amend1",
             "--defences", AMEND1_DEFS],
            [PY, "scripts/analyze_e02.py", "--method", "tabayyun_anchored2", "--out", "scorecard_amend1",
             "results/e02/e02_dense_amend1.json", "results/e02/e02_locality_amend1.json"],
            [PY, "scripts/analyze_e02.py", "--method", "tabayyun_anchored", "--out", "scorecard_day4",
             "results/e02/e02_dense.json", "results/e02/e02_locality.json"]],
        # Amendment 2: 2026 memory defences added to the comparison set, fresh seeds 120-129
        6: [[PY, "experiments/e02_synthetic_defence.py", "--seeds", "10", "--seed_offset", "120",
             "--n", "10", "--support", "all", "--tag", "dense_amend2", "--defences", AMEND2_DEFS],
            [PY, "experiments/e02_synthetic_defence.py", "--seeds", "10", "--seed_offset", "120",
             "--n", "20", "--support", "minority", "--fracs", "0.1,0.15", "--tag", "locality_amend2",
             "--defences", AMEND2_DEFS],
            [PY, "scripts/analyze_e02.py", "--method", "tabayyun_anchored2", "--out", "scorecard_amend2",
             "--baselines", AMEND2_BASE,
             "results/e02/e02_dense_amend2.json", "results/e02/e02_locality_amend2.json"]],
        # Tier B: train two memory LMs on GPU, then exploratory attack runs (trials 0-99)
        7: [[PY, "experiments/e03_mqar_train.py", "--device", dev, "--steps", "8000", "--batch", "128",
             "--d_model", "128", "--dk", "64", "--max_pairs", "24", "--max_segments", "6", "--tag", "memlm_d128"],
            [PY, "experiments/e03_mqar_train.py", "--device", dev, "--steps", "8000", "--batch", "128",
             "--d_model", "256", "--dk", "128", "--max_pairs", "24", "--max_segments", "6", "--tag", "memlm_d256"],
            [PY, "experiments/e04_mqar_attack.py", "--ckpt", "checkpoints/memlm_d128.pt", "--device", dev,
             "--trials", "100", "--trial_offset", "0", "--tag", "d128_explore"],
            [PY, "experiments/e04_mqar_attack.py", "--ckpt", "checkpoints/memlm_d256.pt", "--device", dev,
             "--trials", "100", "--trial_offset", "0", "--tag", "d256_explore"]],
        # clean-only tuning of nu_rel / gamma (no attacked runs are looked at)
        8: [[PY, "scripts/tune_e04_clean.py"]],
        # Amendment 4: Tier-B confirmatory, trials 200-299, both models, R in {1,3}
        9: [[PY, "experiments/e04_mqar_attack.py", "--ckpt", "checkpoints/memlm_d128.pt", "--device", dev,
             "--trials", "100", "--trial_offset", "200", "--obs_rounds", "1,3", "--tag", "d128_confirm"],
            [PY, "scripts/analyze_e04.py", "results/e04/e04_d128_confirm.json"],
            [PY, "experiments/e04_mqar_attack.py", "--ckpt", "checkpoints/memlm_d256.pt", "--device", dev,
             "--trials", "100", "--trial_offset", "200", "--obs_rounds", "1,3", "--tag", "d256_confirm"],
            [PY, "scripts/analyze_e04.py", "results/e04/e04_d256_confirm.json"]],
        # scaling ablation (Day 26 pulled forward): a larger memory LM
        # Amendment 6: federation confirmatory (CPU workers), trials 400-419
        11: [[PY, "experiments/e06_federated.py", "--trials", "20", "--trial_offset", "400", "--rounds", "8",
              "--workers", str(max(1, (os.cpu_count() or 2) - 1)), "--tag", "confirm"]],
        # Amendment 7: ablations (CPU workers, seeds 500-509) + d512 scaling replication of Amendment 4
        12: [[PY, "experiments/e07_ablations.py", "--seeds", "10", "--seed_offset", "500", "--tag", "amend7"],
             [PY, "experiments/e04_mqar_attack.py", "--ckpt", "checkpoints/memlm_d512.pt", "--device", dev,
              "--trials", "100", "--trial_offset", "200", "--obs_rounds", "1,3", "--tag", "d512_confirm"],
             [PY, "scripts/analyze_e04.py", "results/e04/e04_d512_confirm.json"]],
        # Amendment 8: Tier C, O-RAN slicing on real ColO-RAN KPIs (CPU workers), trials 600-619
        13: [[PY, "experiments/e08_oran.py", "--trials", "20", "--trial_offset", "600", "--tag", "confirm"],
             [PY, "scripts/analyze_e08.py", "results/e08/e08_confirm_summary.json"]],
        # Amendment 9: limits and failure modes (H4 negative regime, Sybils beyond f, upstream, liveness)
        14: [[PY, "experiments/e09_limits.py", "--seeds", "10", "--seed_offset", "700", "--tag", "amend9"]],
        # Amendment 10: Tier D, memory retrofitted on frozen pretrained LMs (CounterFact), trials 800-899
        15: [[PY, "-m", "pip", "install", "-q", "transformers>=4.45"]] + [c for m, tag in
             [("gpt2-xl", "gpt2xl"), ("Qwen/Qwen2.5-1.5B", "qwen15b")] for c in
             [[PY, "experiments/e10_lm_retrofit.py", "--model", m, "--device", dev, "--tune"],
              [PY, "experiments/e10_lm_retrofit.py", "--model", m, "--device", dev, "--trials", "100",
               "--trial_offset", "800", "--obs_rounds", "1,3", "--tag", f"{tag}_confirm"],
              [PY, "scripts/analyze_e04.py", f"results/e10/e10_{tag}_confirm.json"]]],
        # Amendment 11: adaptive gradient attacker on Tier D (GPU), trials 900-919
        16: [c for m, tag in [("gpt2-xl", "gpt2xl"), ("Qwen/Qwen2.5-1.5B", "qwen15b")] for c in
             [[PY, "experiments/e11_lm_adaptive.py", "--model", m, "--device", dev, "--trials", "20",
               "--trial_offset", "900", "--tag", f"{tag}_confirm"],
              [PY, "scripts/analyze_e05.py", f"results/e11/e11_{tag}_confirm_summary.json"]]],
        # Amendment 12: union adaptive attacker on Tier D (GPU), trials 920-939
        17: [c for m, tag in [("gpt2-xl", "gpt2xl"), ("Qwen/Qwen2.5-1.5B", "qwen15b")] for c in
             [[PY, "experiments/e11_lm_adaptive.py", "--model", m, "--device", dev, "--union", "--trials", "20",
               "--trial_offset", "920", "--tag", f"{tag}_union"],
              [PY, "scripts/analyze_e11u.py", f"results/e11/e11_{tag}_union_summary.json"]]],
        # Amendment 13: union adaptive attacker on Tier B (CPU workers), trials 330-359
        18: [c for tag in ("d128", "d256", "d512") for c in
             [[PY, "experiments/e05_adaptive.py", "--ckpt", f"checkpoints/memlm_{tag}.pt", "--union", "--trials", "30",
               "--trial_offset", "330", "--steps", "100", "--workers", str(max(1, (os.cpu_count() or 2) - 1)),
               "--tag", f"{tag}_union"],
              [PY, "scripts/analyze_e11u.py", f"results/e05/e05_{tag}_union_summary.json"]]],
        # Amendment 14: witness complexity (Thm 6), CPU workers, seeds 1000-1009
        19: [[PY, "experiments/e12_witness.py", "--seeds", "10", "--seed_offset", "1000", "--tag", "amend14"],
             [PY, "scripts/analyze_e12.py", "results/e12/e12_amend14_summary.json"]],
        # Amendment 15: Tabayyun-W + certify-or-abstain under the union attacker (Tier B, CPU), trials 360-389
        20: [c for tag in ("d128", "d256", "d512") for c in
             [[PY, "experiments/e05_adaptive.py", "--ckpt", f"checkpoints/memlm_{tag}.pt", "--union", "--trials", "30",
               "--trial_offset", "360", "--steps", "100", "--workers", str(max(1, (os.cpu_count() or 2) - 1)),
               "--defences", "tabayyun,tabayyun_strict,tabayyun_w,agg_trmean", "--tag", f"{tag}_w"]]] +
            [[PY, "experiments/e05_adaptive.py", "--ckpt", "checkpoints/memlm_d128.pt", "--union", "--trials", "30",
              "--trial_offset", "360", "--steps", "100", "--workers", str(max(1, (os.cpu_count() or 2) - 1)),
              "--defences", "tabayyun_w", "--eps_w", "2.0", "--cells", "12", "--tag", "d128_wcontrol"],
             [PY, "scripts/analyze_e15.py", "results/e05/e05_d128_w_summary.json", "results/e05/e05_d256_w_summary.json",
              "results/e05/e05_d512_w_summary.json", "--control", "results/e05/e05_d128_wcontrol_summary.json"]],
        # Amendment 16: Tabayyun-W, static protocol on Tier B (GPU) and Tier D (GPU), union attacker on Tier D
        21: [c for t in ("d128", "d256", "d512") for c in
             [[PY, "experiments/e04_mqar_attack.py", "--ckpt", f"checkpoints/memlm_{t}.pt", "--device", dev,
               "--trials", "100", "--trial_offset", "1100", "--obs_rounds", "1,3",
               "--defences", "titans,agg_mean,agg_trmean,agg_median,agg_krum,agg_geomed,robustrag,smsr,tma_corr,"
               "tabayyun,tabayyun_strict,tabayyun_w", "--tag", f"{t}_w_confirm"],
              [PY, "scripts/analyze_e04.py", f"results/e04/e04_{t}_w_confirm.json"]]] +
            [c for m, t in [("gpt2-xl", "gpt2xl"), ("Qwen/Qwen2.5-1.5B", "qwen15b")] for c in
             [[PY, "experiments/e10_lm_retrofit.py", "--model", m, "--device", dev, "--tune_w"],
              [PY, "experiments/e10_lm_retrofit.py", "--model", m, "--device", dev, "--trials", "100",
               "--trial_offset", "1100", "--obs_rounds", "1,3",
               "--defences", "titans,agg_mean,agg_trmean,agg_median,agg_krum,agg_geomed,robustrag,smsr,tma_corr,"
               "tabayyun,tabayyun_strict,tabayyun_w", "--tag", f"{t}_w_confirm"],
              [PY, "scripts/analyze_e04.py", f"results/e10/e10_{t}_w_confirm.json"],
              [PY, "experiments/e11_lm_adaptive.py", "--model", m, "--device", dev, "--union", "--trials", "20",
               "--trial_offset", "1200", "--defences", "tabayyun_strict,tabayyun_w,agg_trmean", "--tag", f"{t}_w_union"]]] +
            [[PY, "scripts/analyze_e16.py", "--static"] + [f"results/e04/e04_{t}_w_confirm.json" for t in ("d128", "d256", "d512")]
             + [f"results/e10/e10_{t}_w_confirm.json" for t in ("gpt2xl", "qwen15b")]
             + ["--union"] + [f"results/e11/e11_{t}_w_union_summary.json" for t in ("gpt2xl", "qwen15b")]],
        # Amendment 17: capacity and cost scaling on Tier D (GPU), trials 1300-1309
        22: [[PY, "experiments/e13_scale.py", "--model", "gpt2-xl", "--device", dev, "--tune_w"],
             [PY, "experiments/e13_scale.py", "--model", "gpt2-xl", "--device", dev, "--trials", "10",
              "--trial_offset", "1300", "--tag", "gpt2xl_scale"],
             [PY, "scripts/analyze_e13.py", "results/e13/e13_gpt2xl_scale_summary.json"]],
        # Amendment 18: sharded certified memory, capacity scaling on Tier D (GPU), trials 1400-1409
        23: [[PY, "experiments/e13_scale.py", "--model", "gpt2-xl", "--device", dev, "--facts_per_shard", "32", "--tune_w"],
             [PY, "experiments/e13_scale.py", "--model", "gpt2-xl", "--device", dev, "--facts_per_shard", "32",
              "--trials", "10", "--trial_offset", "1400", "--tag", "gpt2xl_sharded"],
             [PY, "scripts/analyze_e13.py", "results/e13/e13_gpt2xl_sharded_summary.json"]],
        # Amendment 19: real multi-source tier (Flight data, CPU); Amendment 20: mid-layer memory (GPU)
        24: [[PY, "experiments/e14_fusion.py", "--tune_w"],
             [PY, "experiments/e14_fusion.py", "--reps", "5", "--rep_offset", "1500", "--tag", "confirm"],
             [PY, "scripts/analyze_e14.py", "results/e14/e14_confirm.json"]] +
            [c for m, t in [("gpt2-xl", "gpt2xl"), ("Qwen/Qwen2.5-1.5B", "qwen15b")] for c in
             [[PY, "experiments/e15_midlayer.py", "--model", m, "--device", dev, "--tune_w"],
              [PY, "experiments/e15_midlayer.py", "--model", m, "--device", dev, "--trials", "20",
               "--trial_offset", "1500", "--tag", f"{t}_confirm"]]] +
            [[PY, "scripts/analyze_e15m.py", "results/e15m/e15m_gpt2xl_confirm_summary.json",
              "results/e15m/e15m_qwen15b_confirm_summary.json"]],
        # Amendment 22 (reviewer round): per-query outcomes before/after poisoning (E16, Tiers B and D),
        # same fact in different wordings (E17, Tier D), repeated memory updates (E18, Tier A, CPU)
        25: [[PY, "experiments/e16_outcomes.py", "--ckpt", "checkpoints/memlm_d128.pt", "--device", dev, "--smoke"],
             [PY, "experiments/e18_updates.py", "--smoke"]] +
            [[PY, "experiments/e16_outcomes.py", "--ckpt", f"checkpoints/memlm_{t}.pt", "--device", dev,
              "--trials", "100", "--trial_offset", "1600", "--tag", t] for t in ("d128", "d256", "d512")] +
            [[PY, "experiments/e16_outcomes.py", "--model", m, "--device", dev, "--trials", "100",
              "--trial_offset", "1600", "--tag", t] for m, t in [("gpt2-xl", "gpt2xl"), ("Qwen/Qwen2.5-1.5B", "qwen15b")]] +
            [[PY, "scripts/analyze_outcomes.py"] + [f"results/e16/e16_{t}.json" for t in ("d128", "d256", "d512", "gpt2xl", "qwen15b")]] +
            [c for m, t in [("gpt2-xl", "gpt2xl"), ("Qwen/Qwen2.5-1.5B", "qwen15b")] for c in
             [[PY, "experiments/e17_paraphrase.py", "--model", m, "--device", dev, "--tune"],
              [PY, "experiments/e17_paraphrase.py", "--model", m, "--device", dev, "--trials", "50",
               "--trial_offset", "1700", "--tag", t]]] +
            [[PY, "experiments/e18_updates.py", "--seeds", "10", "--seed_offset", "1800"]],
        10: [[PY, "experiments/e03_mqar_train.py", "--device", dev, "--steps", "8000", "--batch", "128",
              "--d_model", "512", "--dk", "256", "--max_pairs", "24", "--max_segments", "6", "--tag", "memlm_d512"]],
    }
    if day not in days:
        sys.exit(f"Day {day}: its commands are added to scripts/run_day.py on that day (see ROADMAP.md)")
    return [[PY, "-m", "pytest", "-q"]] + days[day]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("day", type=int)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    dev = a.device
    if dev is None:
        try:
            import torch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            dev = "cpu"
    out_dir = ROOT / "results" / f"day{a.day:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = out_dir / "console.txt"
    failed = []
    with open(log, "w", encoding="utf-8") as fh:
        fh.write(f"# Day {a.day}  device={dev}  started {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        for cmd in plan(a.day, dev):
            line = " ".join(Path(c).name if c == PY else c for c in cmd)
            print(f"\n=== {line}", flush=True)
            fh.write(f"\n=== {line}\n")
            t = time.time()
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace")
            for out in p.stdout:
                print(out, end="", flush=True)
                fh.write(out)
            p.wait()
            msg = f"--- exit {p.returncode} in {time.time() - t:.1f}s\n"
            print(msg, end=""); fh.write(msg); fh.flush()
            if p.returncode != 0:
                failed.append(line)
        fh.write(f"\n# finished {time.strftime('%Y-%m-%d %H:%M:%S')}; failed: {failed or 'none'}\n")
    print(f"\nSaved log to {log.relative_to(ROOT)}")
    if failed:
        print("FAILED:", *failed, sep="\n  ")
    print(f'\nNext:  git add results  ;  git commit -m "Day {a.day} results"  ;  git push')
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
