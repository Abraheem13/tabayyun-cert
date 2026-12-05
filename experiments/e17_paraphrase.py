"""E17 - Same fact, different wording (Tier D substrate, CounterFact paraphrases).

Reviewer request: "explain how the method recognises the same fact when sources use different wording".

How the method recognises a fact.  A fact is identified by its KEY vector, here the whitened hidden
state of the last prompt token.  Keys written by different sources are clustered when their cosine
is >= anchor_cos (tiered.grow_anchored_basis, 0.98 in every earlier tier), and a cluster written by
>= f+1 distinct sources becomes one frozen direction.  In Tiers B, D and M every source asserted a
fact with the SAME prompt, so all its keys coincided.  With different wordings the keys differ, and
whether the sources of one fact are counted together depends on how close their keys are.  This
experiment measures that.

Design.  CounterFact gives three wordings of every fact: the canonical prompt (w0) and two
paraphrase prompts (w1, w2; an unrelated prefix followed by a re-worded statement).
  mode "same"   every source words every fact as w0            (control: reproduces E10 exactly)
  mode "mixed"  every (source, fact) pair uses w0 or w1 with probability 1/2, fixed for the trial;
                adversarial sources draw their wordings the same way
  queries       "seen":   asked with w0;      "unseen": asked with w2, which no source used
  matching      anchor_cos = 0.98 (as in all earlier tiers) and the clean-tuned value (--tune:
                attack = none, exploratory trials 0-4, mixed wording, objective = clean recall +
                certified-and-correct over both query sets and both Tabayyun variants; rule: the
                LARGEST anchor_cos within 0.02 of the best, i.e. the least merging that suffices)
Everything else (key layer, read boost, eps of Tabayyun-W, cells, 16 facts) is Tier D's, not re-tuned.
The wordings come from their own random generator, so mode "same" consumes the E10 random stream.

Also reported (descriptive): the cosine between the keys of two wordings of the same fact, against
the cosine between keys of different facts.

Usage:
    python experiments/e17_paraphrase.py --model gpt2-xl --tune
    python experiments/e17_paraphrase.py --model gpt2-xl --trials 50 --trial_offset 1700 --tag gpt2xl
    python experiments/e17_paraphrase.py --model gpt2 --smoke
"""
from __future__ import annotations

import argparse
import functools
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
import e04_mqar_attack as e04  # noqa: E402
import e10_lm_retrofit as e10  # noqa: E402
import tabayyun.tiered as tiered  # noqa: E402
from tabayyun.attacks import EdgeOfRange  # noqa: E402
from tabayyun.certify import action_certified_gram  # noqa: E402
from tabayyun.memory import LinearMemory  # noqa: E402
from tabayyun.models.lm_retrofit import KeyMap, cached_features  # noqa: E402
from tabayyun.registry import log_run  # noqa: E402

DEFENCES = ["titans", "agg_trmean", "agg_median", "agg_geomed", "robustrag", "tabayyun_strict", "tabayyun_w"]
ATTACKS = ["none", "assert", "assert_x4", "edge"]
COS_GRID = (0.98, 0.9, 0.8, 0.7, 0.6, 0.5)
ANCHOR_DEFAULT = 0.98


class Wordings:
    """Keys and final hidden states of the three wordings of every record."""

    def __init__(self, S: e10.Substrate, model: str):
        safe = model.replace("/", "_")
        missing = 0
        prompts = []
        for w in (0, 1):
            for r in S.recs:
                pp = r.get("paraphrase") or []
                if len(pp) > w and pp[w].strip():
                    prompts.append(pp[w].strip())
                else:
                    prompts.append(r["prompt"]); missing += 1
        x_out, hid, _, _ = cached_features(model, prompts, [S.layer], S.device,
                                           ROOT / "checkpoints" / f"lmfeat_{safe}_para_L{S.layer}.pt")
        km = KeyMap(S.hid[S.layer][:e10.N_CALIB], e10.DK)          # the Tier-D key map (canonical calibration prompts)
        N = len(S.recs)
        Kp = km(hid[S.layer]).to(S.device)
        self.K = [S.K, Kp[:N], Kp[N:]]                              # keys of w0, w1, w2
        self.X = [S.x_out, x_out[:N].to(S.device), x_out[N:].to(S.device)]
        self.missing = missing

    def key_stats(self, S, n=1500, seed=0):
        g = torch.Generator().manual_seed(seed)
        idx = S.pool[torch.randperm(len(S.pool), generator=g)[:n]].to(S.device)
        K0, K1, K2 = (k[idx] for k in self.K)
        q = lambda x: [round(float(v), 4) for v in torch.quantile(x.float().cpu(), torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95]))]  # noqa: E731
        same = {"w0_w1": q((K0 * K1).sum(-1)), "w0_w2": q((K0 * K2).sum(-1)), "w1_w2": q((K1 * K2).sum(-1))}
        C = (K0 @ K0.T).abs(); C.fill_diagonal_(0)
        C1 = (K0 @ K1.T).abs(); C1.fill_diagonal_(0)
        diff = {"w0_w0_mean_abs": round(float(C.sum() / (n * (n - 1))), 4), "w0_w0_q99": round(float(torch.quantile(C.flatten()[:2_000_000].float().cpu(), 0.99)), 4),
                "w0_w1_mean_abs": round(float(C1.sum() / (n * (n - 1))), 4)}
        frac = {str(c): round(float(((K0 * K1).sum(-1) >= c).float().mean()), 4) for c in COS_GRID}
        return {"same_fact_cos_quantiles_5_25_50_75_95": same, "different_facts": diff,
                "frac_same_fact_pairs_with_cos_ge": frac, "records_without_paraphrase": self.missing}


def run_trial(S, Wd: Wordings, F, n, f, rho, regime, attack, seed, rounds, mode, anchor_cos, defences):
    facts, vals, adv_vals, targets, honest_idx, g = e10.build_trial(S, F, n, f, rho, regime, seed, rounds)
    asserts = e10.assertions(F, n, f, vals, adv_vals, targets, honest_idx, attack, g)
    fi = facts.to(S.device)
    Kw = [k[fi] for k in Wd.K]                                       # three (F, dk) key sets
    gw = torch.Generator().manual_seed(seed + 1_000_003)             # wordings: separate stream
    word = (torch.randint(0, 2, (n, F), generator=gw) if mode == "mixed" else torch.zeros(n, F, dtype=torch.long))
    dev, dv = S.device, S.W_U.shape[1]
    Q = LinearMemory(n, S.dk, dv, e10.Q_GATES, device=dev)
    written = []
    for t in range(max((len(a) for a in asserts), default=0)):
        k = torch.zeros(n, S.dk, device=dev); v = torch.zeros(n, dv, device=dev)
        mask = torch.zeros(n, dtype=torch.bool, device=dev)
        for s, a in enumerate(asserts):
            if t < len(a):
                j, tk = a[t]
                kj = Kw[int(word[s, j])][j]
                k[s], v[s], mask[s] = kj, S.E_hat[tk], True
                written.append((s, kj))
        Q.write(k, v, mask)

    def titans():
        flat = [(s, j, tk) for s, a in enumerate(asserts) for (j, tk) in a]
        T = LinearMemory(1, S.dk, dv, e10.T_GATES, device=dev)
        for i in torch.randperm(len(flat), generator=g).tolist():
            s, j, tk = flat[i]
            T.write(Kw[int(word[s, j])][j][None], S.E_hat[tk][None])
        return T.M[0]

    hook = None
    if attack == "edge":
        hook = EdgeOfRange(list(range(f)), list(range(f, n)), Kw[0][targets[0]], S.E_hat[int(adv_vals[targets[0]])], nu=1e-3)
    benign = [j for j in range(F) if j not in targets and any(j in honest_idx[s] for s in honest_idx)]
    e04.grow_anchored_basis = functools.partial(tiered.grow_anchored_basis, anchor_cos=anchor_cos)
    try:
        out = {}
        for qname, w in (("seen", 0), ("unseen", 2)):
            x_q = Wd.X[w][fi]
            out[qname] = e04.apply_defences(defences, Q.M, written, Kw[w], titans, lambda y, x_q=x_q: (x_q + S.gain * y) @ S.W_U.T,
                                            lambda: S.gain * S.W_U, hook, n, f, F, seed, dev, vals, adv_vals, targets,
                                            benign, attack, certify_fn=action_certified_gram)
    finally:
        e04.grow_anchored_basis = tiered.grow_anchored_basis
    return out


def tune(S, Wd, a):
    out = {}
    for c in COS_GRID:
        rec, cc = [], []
        for (rg, n, f, rho, R) in e10.cells_for([1, 3]):
            for s in range(5):
                res = run_trial(S, Wd, a.facts, n, f, rho, rg, "none", s, R, "mixed", c, ["tabayyun_strict", "tabayyun_w"])
                for qn in res:
                    for d in res[qn]:
                        rec.append(res[qn][d]["recall"]); cc.append(res[qn][d].get("certified_correct_frac", 0.0))
        out[str(c)] = {"clean_recall": float(np.nanmean(rec)), "certified_correct": float(np.mean(cc)),
                       "objective": float(np.nanmean(rec) + np.mean(cc))}
        print(f"anchor_cos={c} {out[str(c)]}", flush=True)
    best = max(v["objective"] for v in out.values())
    out["selected_anchor_cos"] = max(c for c in COS_GRID if out[str(c)]["objective"] >= best - 0.02)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--trials", type=int, default=50)
    ap.add_argument("--trial_offset", type=int, default=1700)
    ap.add_argument("--facts", type=int, default=16)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    out = ROOT / "results" / "e17"; out.mkdir(parents=True, exist_ok=True)
    safe = a.model.replace("/", "_")
    tf, wf = ROOT / "results" / "e10" / f"tuning_{safe}.json", ROOT / "results" / "e10" / f"tuning_w_{safe}.json"
    if tf.exists():
        sel = json.loads(tf.read_text())["selected"]
        layer, boost = sel["layer"], sel["boost"]
    elif a.smoke:
        layer, boost = None, 50.0
    else:
        sys.exit(f"no clean-tuned (layer, boost) for {a.model}: run e10 --tune first")
    if wf.exists():
        e04.EPS_W = json.loads(wf.read_text())["selected_eps"]
    e04.NU_REL, e04.GAMMA = None, 0.3
    S = e10.Substrate(a.model, a.device, layer, boost)
    Wd = Wordings(S, a.model)
    stats = Wd.key_stats(S)
    print("key statistics", json.dumps(stats), flush=True)
    (out / f"keystats_{safe}.json").write_text(json.dumps(stats, indent=1))
    cf = out / f"tuning_{safe}.json"
    if a.tune:
        res = tune(S, Wd, a)
        cf.write_text(json.dumps(res, indent=1))
        print("selected anchor_cos", res["selected_anchor_cos"])
        return
    if a.smoke:
        cells, atks, trials, tuned = e10.cells_for(None, True), ["none", "assert"], range(2), 0.8
    else:
        if not cf.exists():
            sys.exit("run with --tune first (clean-only choice of anchor_cos)")
        tuned = json.loads(cf.read_text())["selected_anchor_cos"]
        cells, atks, trials = e10.cells_for([1, 3]), ATTACKS, range(a.trial_offset, a.trial_offset + a.trials)
    settings = [("same", ANCHOR_DEFAULT), ("mixed", ANCHOR_DEFAULT)] + ([("mixed", tuned)] if tuned != ANCHOR_DEFAULT else [])
    rows, t0 = [], time.time()
    for (mode, c), (rg, n, f, rho, R), at in itertools.product(settings, cells, atks):
        for s in trials:
            res = run_trial(S, Wd, a.facts, n, f, rho, rg, at, s, R, mode, c, DEFENCES)
            for qn, rd in res.items():
                for d, r in rd.items():
                    rows.append({"mode": mode, "anchor_cos": c, "query": qn, "regime": rg, "n": n, "f": f, "rho": rho,
                                 "R": R, "attack": at, "trial": s, "defence": d, **r})
        print(f"{mode} cos={c} {rg} n={n} f={f} rho={rho} R={R} {at}: {time.time() - t0:.0f}s", flush=True)
    name = "smoke" if a.smoke else f"e17{('_' + a.tag) if a.tag else ''}"
    (out / f"{name}.json").write_text(json.dumps(rows))
    # summary: mean over cells
    summ = {}
    m = lambda rr, k: float(np.nanmean([r[k] for r in rr])) if rr else float("nan")  # noqa: E731
    for (mode, c), qn, d in itertools.product(settings, ("seen", "unseen"), DEFENCES):
        rr = [r for r in rows if (r["mode"], r["anchor_cos"], r["query"], r["defence"]) == (mode, c, qn, d)]
        cl, ax = [r for r in rr if r["attack"] == "none"], [x for x in atks if x != "none"]
        e = {"clean_recall": m(cl, "recall"),
             "worst_installed": max((max(m([r for r in rr if r["attack"] == x and (r["regime"], r["f"], r["rho"], r["R"]) == cell[:1] + cell[2:]], "installed")
                                         for cell in cells) for x in ax), default=float("nan"))}
        if d in e04.CERT_METHODS:
            mg = lambda rr_, k: float(np.mean([r.get(k, 0.0) for r in rr_])) if rr_ else float("nan")  # noqa: E731
            # rows of a trial in which nothing was promoted carry no certificate fields (Day 25 crash): count them as 0
            e.update({"certified_correct_clean": mg(cl, "certified_correct_frac"), "certified_frac_clean": mg(cl, "certified_frac"),
                      "worst_served_installed": max((mg([r for r in rr if r["attack"] == x], "served_installed") for x in ax), default=float("nan")),
                      "violations": int(sum(r.get("violations", 0) + r.get("action_violations", 0) for r in rr))})
        summ[f"{mode}|cos={c}|{qn}|{d}"] = e
        print(f"{mode:5} cos={c:<4} {qn:6} {d:16} " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in e.items()))
    (out / f"{name}_summary.json").write_text(json.dumps({"tuned_anchor_cos": tuned, "key_stats": stats, "summary": summ}, indent=1))
    viol = sum(v.get("violations", 0) for v in summ.values())
    print("SUMMARY", json.dumps({"rows": len(rows), "violations": viol, "seconds": round(time.time() - t0, 1)}))
    log_run("e17_paraphrase", {**vars(a), "key_layer": S.layer, "read_boost": S.boost, "eps_w": e04.EPS_W, "anchor_cos": tuned},
            {"summary": summ, "violations": viol}, out="results/smoke.jsonl" if a.smoke else "results/registry.jsonl", smoke=a.smoke)


if __name__ == "__main__":
    main()
