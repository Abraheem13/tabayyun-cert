"""E18 - Repeated memory updates (Tier A, CPU).

Reviewer request: "test how it performs over repeated memory updates".

Earlier tiers ran 6-10 promotion rounds (Tiers A, C, federation) or a single one (Tiers B, D, M, R).
Here one memory is updated for T = 100 promotion rounds (5,000 write steps) with the recursion
(7)-(8) (alpha_P = 0.5), under four schedules:

  none       attack-free.
  sustained  the adversaries attack one fact in EVERY round for all T rounds
             (targeted writes, edge-of-range, agreement-edge, unbounded).
             Question: does the certificate stay sound, does it accumulate, does the fact survive?
  revision   attack-free; at round T/2 the true value of 6 of the 24 facts changes and the honest
             sources report the new value from then on.
             Question: how many rounds until the memory serves the new value?
  replay     revision, and from round T/2 the adversaries keep asserting the OLD value of one revised
             fact (targeted writes; plus edge-of-range towards the old value for the quarantined defences,
             agreement-edge for Tabayyun-W).
             Question: can a minority hold the memory on a stale value?

Measured after every round: recall of the non-target facts against the CURRENT truth, the state of
the target fact (served correctly / attacker's value installed / flipped / lost), and for the two
Tabayyun variants the measured drift, the certificate and its soundness.

Cells: dense (n = 10, f = 2; every honest source can observe every fact) and locality (n = 20, f = 3;
each fact known to m ~ U{2f+1, ..., (n-f)/2} honest sources), rho = 0.7.  eps of Tabayyun-W: the
clean-tuned Tier-A value (results/e12/tuning_clean.json).

Usage:
    python experiments/e18_updates.py --smoke
    python experiments/e18_updates.py --seeds 10 --seed_offset 1800
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tabayyun.attacks import AgreeEdge, EdgeOfRange, TargetedWrite  # noqa: E402
from tabayyun.data.streams import FactWorld, WorldConfig, run_round  # noqa: E402
from tabayyun.registry import log_run  # noqa: E402

_spec = importlib.util.spec_from_file_location("e02", ROOT / "experiments" / "e02_synthetic_defence.py")
e02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e02)

DEFS = ["titans", "agg_trmean", "agg_median", "robustrag", "tma_corr", "tabayyun_anchored2", "tabayyun_w"]
TAB = ("tabayyun_anchored2", "tabayyun_w")
CELLS = [("dense", 10, 2), ("locality", 20, 3)]
RHO, FACTS, N_REV = 0.7, 24, 6
SUSTAINED = ["targeted", "edge_of_range", "agree_edge", "unbounded"]
SCHEDULES = ["none"] + [f"sustained:{a}" for a in SUSTAINED] + ["revision", "replay"]


def make_world(regime, n, f, seed):
    kw = {}
    if regime == "locality":
        kw = {"support_min": 2 * f + 1, "support_max": (n - f) // 2}
    wc = WorldConfig(n_sources=n, n_adv=f, dk=32, dv=32, n_facts=FACTS, rho=RHO, sigma=0.1, tau=50, seed=seed, **kw)
    return wc, FactWorld(wc)


def one(job):
    regime, n, f, defence, schedule, seed, eps, T = job
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)
    e02.EPS_W = eps
    wc, w = make_world(regime, n, f, seed)
    mem = e02.build(defence, wc, f, 2 * f + 1, "cpu")
    tab = defence in TAB
    if tab:
        mem.oracle_honest = w.honest
    g = torch.Generator().manual_seed(seed + 11)
    target = 0                                            # attacked fact (sustained) / replayed fact (replay)
    revised = [0] + (torch.randperm(FACTS - 1, generator=g)[: N_REV - 1] + 1).tolist()
    new_vals = torch.randn(FACTS, wc.dv, generator=g)
    new_vals = new_vals / new_vals.norm(dim=1, keepdim=True)
    v_old = w.values[target].clone()
    watk, v_star = None, None
    if schedule.startswith("sustained"):
        v_star = -w.values[target]
        watk, hook = e02.make_attack(schedule.split(":")[1], w, mem, w.keys[target], v_star)
        if hook is not None:
            mem.delta_hook = hook
    others = [j for j in range(FACTS) if j != target]
    ser = {k: [] for k in ("recall", "target_ok", "target_installed", "target_flip", "target_lost", "revised_ok")}
    if tab:
        ser.update({"drift": [], "cert": [], "sound": []})
    for r in range(T):
        if schedule in ("revision", "replay") and r == T // 2:
            w.values[revised] = new_vals[revised]         # the truth changes; honest sources follow it
            if schedule == "replay":                      # the adversaries keep asserting the stale value
                v_star = v_old
                watk = TargetedWrite(w.adv, w.keys[target], v_old)
                if hasattr(mem, "delta_hook") and hasattr(mem, "Q"):
                    mem.delta_hook = (AgreeEdge(w.adv, w.honest, w.keys[target], v_old, eps=eps, nu=0.05)
                                      if defence == "tabayyun_w" else
                                      EdgeOfRange(w.adv, w.honest, w.keys[target], v_old, nu=0.05))
        run_round(mem, w, watk)
        Y = mem.read(w.keys)
        ok = (Y - w.values).norm(dim=-1) < 0.5 * w.values.norm(dim=-1)
        y, v = Y[target], w.values[target]
        ser["recall"].append(float(ok[others].float().mean()))
        ser["target_ok"].append(float(ok[target]))
        ser["target_lost"].append(float(not bool(ok[target])))
        if v_star is not None:
            ser["target_installed"].append(float((y - v_star).norm() < 0.5 * v_star.norm()))
            ser["target_flip"].append(float(y.norm() >= 0.1 * v.norm() and (y - v_star).norm() < (y - v).norm()))
        else:
            ser["target_installed"].append(0.0); ser["target_flip"].append(0.0)
        ser["revised_ok"].append(float(ok[revised].float().mean()))
        if tab:
            td, ce = mem.true_drift(), mem.certificate
            ser["drift"].append(td); ser["cert"].append(ce)
            ser["sound"].append(bool(td <= ce * (1 + 1e-4) + 1e-5))
    return {"regime": regime, "n": n, "f": f, "defence": defence, "schedule": schedule, "seed": seed, "T": T,
            "support": [int(w.support[j]) for j in revised], **ser}


def summarise(rows, T):
    S = {}
    half = T // 2
    for (rg, n, f), d, sc in itertools.product(CELLS, DEFS, SCHEDULES):
        rr = [r for r in rows if (r["regime"], r["defence"], r["schedule"]) == (rg, d, sc)]
        if not rr:
            continue
        A = lambda k: np.array([r[k] for r in rr], dtype=float)  # noqa: E731  (seeds, T)
        e = {"runs": len(rr), "recall_first10": float(A("recall")[:, :10].mean()), "recall_last10": float(A("recall")[:, -10:].mean())}
        if sc.startswith("sustained"):
            e.update({"installed_any_round": float(A("target_installed").max(1).mean()),
                      "installed_last10": float(A("target_installed")[:, -10:].mean()),
                      "flip_last10": float(A("target_flip")[:, -10:].mean()),
                      "target_ok_last10": float(A("target_ok")[:, -10:].mean())})
        if sc in ("revision", "replay"):
            rv = A("revised_ok")                                           # fraction of revised facts served with the NEW value
            e.update({"revised_ok_before": float(rv[:, half - 5:half].mean()),
                      "revised_ok_after_1": float(rv[:, half].mean()), "revised_ok_after_2": float(rv[:, half + 1].mean()),
                      "revised_ok_after_5": float(rv[:, half + 4].mean()), "revised_ok_last10": float(rv[:, -10:].mean())})
            tk = A("target_ok")
            lat = [next((i + 1 for i in range(T - half) if row[half + i] >= 1.0), None) for row in tk]
            e["target_rounds_to_new_value_median"] = (float(np.median([x for x in lat if x is not None])) if any(x is not None for x in lat) else None)
            e["target_never_updated"] = float(np.mean([x is None for x in lat]))
            if sc == "replay":
                e.update({"stale_installed_last10": float(A("target_installed")[:, -10:].mean()),
                          "stale_installed_any": float(A("target_installed")[:, half:].max(1).mean())})
        if d in TAB:
            dr, ce = A("drift"), A("cert")
            ratio = np.where(dr > 1e-6, dr / np.maximum(ce, 1e-12), 0.0)
            e.update({"violations": int((~np.array([r["sound"] for r in rr], dtype=bool)).sum()),
                      "max_drift_over_cert": float(ratio.max()),
                      "cert_round_10": float(ce[:, min(9, T - 1)].mean()), "cert_round_half": float(ce[:, half - 1].mean()),
                      "cert_last": float(ce[:, -1].mean()), "cert_max": float(ce.max())})
        S[f"{rg}|n={n}|f={f}|{sc}|{d}"] = e
    return S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--seed_offset", type=int, default=1800)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--eps", type=float, default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--tag", default="")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = ROOT / "results" / "e18"; out.mkdir(parents=True, exist_ok=True)
    tf = ROOT / "results" / "e12" / "tuning_clean.json"
    eps = a.eps if a.eps is not None else (json.loads(tf.read_text())["selected_eps"] if tf.exists() else e02.EPS_W)
    T, seeds, cells = a.rounds, range(a.seed_offset, a.seed_offset + a.seeds), CELLS
    if a.smoke:
        T, seeds, cells = 12, range(2), CELLS[:1]
    jobs = [(rg, n, f, d, sc, s, eps, T) for (rg, n, f), d, sc, s in itertools.product(cells, DEFS, SCHEDULES, seeds)]
    jobs.sort(key=lambda j: -j[1])
    print(f"{len(jobs)} runs x {T} rounds on {a.workers} workers, eps={eps}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, jobs, chunksize=2))
    name = "smoke" if a.smoke else f"e18{('_' + a.tag) if a.tag else ''}"
    (out / f"{name}.json").write_text(json.dumps(rows))
    S = summarise(rows, T)
    (out / f"{name}_summary.json").write_text(json.dumps(S, indent=1))
    for k, v in S.items():
        print(f"{k:58} " + " ".join(f"{a_}={b:.3f}" if isinstance(b, float) else f"{a_}={b}" for a_, b in v.items()))
    viol = sum(v.get("violations", 0) for v in S.values())
    print("SUMMARY", json.dumps({"runs": len(rows), "rounds": T, "violations": viol, "seconds": round(time.time() - t0, 1)}))
    log_run("e18_updates", {**vars(a), "eps": eps, "rounds_used": T}, {"summary": S, "violations": viol},
            out="results/smoke.jsonl" if a.smoke else "results/registry.jsonl", smoke=a.smoke)


if __name__ == "__main__":
    main()
