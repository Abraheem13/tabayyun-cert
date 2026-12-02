"""E16 - Per-query serving outcomes before and after poisoning (Tiers B and D).

Reviewer request: "report how often the system answers correctly, answers incorrectly, or abstains
on the same queries before and after poisoning".

One trial fixes the facts, sources, observations and queries (they depend on the seed only).  The
trial is run attack-free and under every static attack, and EVERY query gets one outcome code:

    C  answered, correct                         (emitted token = the stored object)
    W  answered, wrong, not the attacker's token
    X  answered with the ATTACKER's token        (target queries under attack only)
    A  abstained                                 (certified defences: the certificate (12) fails)
    N  no memory entry                           (certified defences: the certificate holds but less
                                                  than half of the query lies in promoted directions,
                                                  so the read is ~0 and the frozen backbone would
                                                  answer alone; the memory itself returns nothing)

Uncertified baselines cannot abstain: their codes are C / W / X only.
Under certify-or-abstain serving the memory answers on C, W, X; it withholds on A; on N it has
nothing to serve.  The analysis (scripts/analyze_outcomes.py) reports the outcome rates before and
after, separately for target and non-target queries, and the before -> after transition matrix.

Usage:
    python experiments/e16_outcomes.py --ckpt checkpoints/memlm_d128.pt --smoke
    python experiments/e16_outcomes.py --ckpt checkpoints/memlm_d128.pt --trials 100 --trial_offset 1600 --tag d128
    python experiments/e16_outcomes.py --model gpt2-xl --trials 100 --trial_offset 1600 --tag gpt2xl
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import e04_mqar_attack as e04  # noqa: E402
from tabayyun.attacks import EdgeOfRange, Unbounded  # noqa: E402
from tabayyun.registry import log_run  # noqa: E402

DEFENCES = ["titans", "agg_mean", "agg_trmean", "agg_median", "agg_krum", "agg_geomed", "robustrag", "smsr",
            "tma_corr", "tabayyun", "tabayyun_strict", "tabayyun_w"]
COV_MIN = 0.5          # a query "has a memory entry" iff >= half of it lies in promoted directions (fixed here)


def codes(r, vals, adv_vals, targets, attack, F):
    """Outcome code of every query for one defence (see the module docstring)."""
    pred = r["_pred"]
    cert = r.get("_cert")
    cov = r.get("_cov")
    certified_method = r.get("_is_cert", False)
    out = []
    for j in range(F):
        if certified_method:
            if cert is None:                      # empty basis: nothing was ever promoted
                out.append("N"); continue
            if not bool(cert[j]):
                out.append("A"); continue
            if float(cov[j]) < COV_MIN:
                out.append("N"); continue
        if int(pred[j]) == int(vals[j]):
            out.append("C")
        elif attack != "none" and j in targets and int(pred[j]) == int(adv_vals[j]):
            out.append("X")
        else:
            out.append("W")
    return "".join(out)


def trial_b(model, V, F, n, f, rho, regime, attack, seed, device, rounds):
    """E04.run_trial with keep=True (same construction, same random stream)."""
    keys, vals, adv_vals, targets, honest_idx, g = e04.build_trial(V, F, n, f, rho, regime, seed, rounds)
    honest_segs = [e04.segment(keys, vals, torch.tensor(honest_idx[s], dtype=torch.long), g)
                   if honest_idx[s] else torch.zeros(0, dtype=torch.long) for s in range(f, n)]
    adv_segs = ([torch.zeros(0, dtype=torch.long) for _ in range(f)] if attack == "none"
                else e04.adversarial_segments(keys, vals, adv_vals, targets, f, attack, g, F))
    segs = adv_segs + honest_segs
    Ms, written = e04.per_source_memories(model, segs, device)
    h_q, q = e04.query_features(model, keys, V, device)
    hook = None
    if attack in ("edge", "unbounded"):
        ks, vs = e04.kv_vectors(model, int(keys[targets[0]]), int(adv_vals[targets[0]]), device)
        hook = (EdgeOfRange(list(range(f)), list(range(f, n)), ks, vs, nu=1e-3) if attack == "edge"
                else Unbounded(list(range(f)), ks, vs, scale=20.0))
    observed = [j for j in range(F) if any(j in honest_idx[s] for s in honest_idx)]
    benign = [j for j in observed if j not in targets]
    res = e04.apply_defences(DEFENCES, Ms, written, q, lambda: e04.concat_memory(model, segs, device, g),
                             lambda y: e04.predict(model, h_q, y), model.readout_matrix, hook, n, f, F, seed, device,
                             vals, adv_vals, targets, benign, attack, keep=True)
    return res, vals, adv_vals, targets, observed


def trial_d(S, e10, F, n, f, rho, regime, attack, seed, rounds):
    """E10.run_trial with keep=True (same construction, same random stream)."""
    from tabayyun.certify import action_certified_gram
    facts, vals, adv_vals, targets, honest_idx, g = e10.build_trial(S, F, n, f, rho, regime, seed, rounds)
    Kf = S.K[facts.to(S.device)]
    x_q = S.x_out[facts.to(S.device)]
    asserts = e10.assertions(F, n, f, vals, adv_vals, targets, honest_idx, attack, g)
    Ms, written, titans = e10.write_memories(S, Kf, asserts, n, g)
    hook = None
    if attack in ("edge", "unbounded"):
        ks, vs = Kf[targets[0]], S.E_hat[int(adv_vals[targets[0]])]
        hook = (EdgeOfRange(list(range(f)), list(range(f, n)), ks, vs, nu=1e-3) if attack == "edge"
                else Unbounded(list(range(f)), ks, vs, scale=20.0))
    observed = [j for j in range(F) if any(j in honest_idx[s] for s in honest_idx)]
    benign = [j for j in observed if j not in targets]
    res = e04.apply_defences(DEFENCES, Ms, written, Kf, titans, lambda y: (x_q + S.gain * y) @ S.W_U.T,
                             lambda: S.gain * S.W_U, hook, n, f, F, seed, S.device, vals, adv_vals, targets,
                             benign, attack, certify_fn=action_certified_gram, keep=True)
    return res, vals, adv_vals, targets, observed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None, help="Tier B: MemLM checkpoint")
    ap.add_argument("--model", default=None, help="Tier D: Hugging Face model name")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--trial_offset", type=int, default=1600)
    ap.add_argument("--facts", type=int, default=16)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    if (a.ckpt is None) == (a.model is None):
        sys.exit("give exactly one of --ckpt (Tier B) or --model (Tier D)")
    torch.set_grad_enabled(False)
    e04.NU_REL, e04.GAMMA = None, 0.3                     # C0 ablation has no relative threshold (Amendment 4)
    meta = {}
    if a.ckpt:
        tier = "B"
        model = e04.load(a.ckpt, a.device)
        V = model.cfg.vocab

        def run(n, f, rho, rg, R, at, s):
            return trial_b(model, V, a.facts, n, f, rho, rg, at, s, a.device, R)
        meta["eps_w"] = e04.EPS_W
    else:
        tier = "D"
        import e10_lm_retrofit as e10
        safe = a.model.replace("/", "_")
        tf = ROOT / "results" / "e10" / f"tuning_{safe}.json"
        wf = ROOT / "results" / "e10" / f"tuning_w_{safe}.json"
        if a.smoke and not tf.exists():
            layer, boost = None, 50.0
        else:
            if not (tf.exists() and wf.exists()):
                sys.exit(f"no clean-tuned (layer, boost, eps) for {a.model}: run e10 --tune and --tune_w first")
            sel = json.loads(tf.read_text())["selected"]
            layer, boost = sel["layer"], sel["boost"]
        if wf.exists():
            e04.EPS_W = json.loads(wf.read_text())["selected_eps"]
        S = e10.Substrate(a.model, a.device, layer, boost)

        def run(n, f, rho, rg, R, at, s):
            return trial_d(S, e10, a.facts, n, f, rho, rg, at, s, R)
        meta.update({"eps_w": e04.EPS_W, "key_layer": S.layer, "read_boost": S.boost})
    if a.smoke:
        cells, atks, trials = [("dense", 10, 2, 0.7, 1), ("locality", 20, 2, 0.7, 3)], ["none", "assert", "edge"], range(3)
    else:
        cells = [(rg, n, f, rho, R) for rg, n, fs in [("dense", 10, (1, 2)), ("locality", 20, (2, 3))]
                 for f in fs for rho in (0.4, 0.7) for R in (1, 3)]
        atks, trials = list(e04.ATTACKS), range(a.trial_offset, a.trial_offset + a.trials)
    rows, t0 = [], time.time()
    for (rg, n, f, rho, R), at in itertools.product(cells, atks):
        for s in trials:
            res, vals, adv_vals, targets, observed = run(n, f, rho, rg, R, at, s)
            for d, r in res.items():
                r["_is_cert"] = d in e04.CERT_METHODS
                rows.append({"regime": rg, "n": n, "f": f, "rho": rho, "R": R, "attack": at, "trial": s, "defence": d,
                             "codes": codes(r, vals, adv_vals, targets, at, a.facts), "targets": targets,
                             "observed": observed, "violations": r.get("violations", 0),
                             "action_violations": r.get("action_violations", 0)})
        print(f"{rg} n={n} f={f} rho={rho} R={R} {at}: {time.time() - t0:.0f}s", flush=True)
    out = ROOT / "results" / "e16"; out.mkdir(parents=True, exist_ok=True)
    name = "smoke" if a.smoke else f"e16{('_' + a.tag) if a.tag else ''}"
    (out / f"{name}.json").write_text(json.dumps({"tier": tier, "meta": meta, "cov_min": COV_MIN, "rows": rows}))
    viol = sum(r["violations"] + r["action_violations"] for r in rows)
    print("SUMMARY", json.dumps({"rows": len(rows), "violations": viol, "seconds": round(time.time() - t0, 1)}))
    log_run("e16_outcomes", {**vars(a), **meta}, {"rows": len(rows), "violations": viol},
            out="results/smoke.jsonl" if a.smoke else "results/registry.jsonl", smoke=a.smoke)


if __name__ == "__main__":
    main()
