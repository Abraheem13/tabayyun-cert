"""Three-outcome serving breakdown (answered correctly / answered incorrectly / abstained) of the
certify-or-abstain memory, BEFORE and AFTER poisoning on the same queries, recomputed from the stored
confirmatory rows.  No experiment is run; nothing is estimated.

Every stored row of a certified defence holds, over ALL F queries of its memory (targets included,
and also facts that no honest source observed, which cannot be answered correctly):
    certified_frac          = fraction of queries that are answered (certificate holds)
    certified_correct_frac  = fraction answered AND correct      (Tier M: final_certified_correct,
                              scored on the token the language model emits)
so that
    correct = certified_correct_frac,  wrong = certified_frac - certified_correct_frac,
    abstain = 1 - certified_frac.
The attack-free run and every attacked run of one (cell, trial) use the same seed, hence the same
facts, sources, observations and queries (build_trial depends on the seed only); rows are paired on
that key.  "Wrong" counts every answered query whose token differs from the stored object, whatever
the cause (honest sources that disagree with the gold label included).

Scope note: the uncertified baselines have no abstain option and their all-query accuracy was not
stored (their `recall` is over observed non-target facts), so they are not in this table; the
per-query outcome run (experiments/e16_outcomes.py) covers them.

Output: results/outcomes/outcomes_stored.json and paper/tifs/data/tab_outcomes.tex
Usage:  python scripts/outcomes_stored.py
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "outcomes"
DATA = ROOT / "paper" / "tifs" / "data"
VARIANTS = [("tabayyun_strict", "Tabayyun-C"), ("tabayyun_w", "Tabayyun-W")]
B = 4000

SOURCES = [   # (tier label, file, pairing key fields, name of the answered-and-correct field)
    ("B", "MemLM 0.20M", "e04/e04_d128_w_confirm.json", ("regime", "f", "rho", "R", "trial"), "certified_correct_frac"),
    ("B", "MemLM 0.66M", "e04/e04_d256_w_confirm.json", ("regime", "f", "rho", "R", "trial"), "certified_correct_frac"),
    ("B", "MemLM 2.36M", "e04/e04_d512_w_confirm.json", ("regime", "f", "rho", "R", "trial"), "certified_correct_frac"),
    ("D", "GPT-2 XL", "e10/e10_gpt2xl_w_confirm.json", ("regime", "f", "rho", "R", "trial"), "certified_correct_frac"),
    ("D", "Qwen2.5-1.5B", "e10/e10_qwen15b_w_confirm.json", ("regime", "f", "rho", "R", "trial"), "certified_correct_frac"),
    ("M", "GPT-2 XL", "e15m/e15m_gpt2xl_confirm.json", ("regime", "f", "rho", "R", "trial"), "final_certified_correct"),
    ("M", "Qwen2.5-1.5B", "e15m/e15m_qwen15b_confirm.json", ("regime", "f", "rho", "R", "trial"), "final_certified_correct"),
    ("R", "Flight", "e14/e14_confirm.json", ("day", "f", "trial"), "certified_correct_frac"),
]


def triple(r, cc):
    a, c = r["certified_frac"], r[cc]
    return np.array([c, a - c, 1.0 - a])


def boot_ci(x, rng):
    x = np.asarray(x)
    bs = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    return [float(x.mean()), float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]


def analyse(rows, key, cc, rng):
    out = {}
    for d, _ in VARIANTS:
        by = defaultdict(dict)                       # pairing key -> attack -> (correct, wrong, abstain)
        tgt = defaultdict(dict)                      # pairing key -> attack -> served-installed on the targets
        for r in rows:
            if r["defence"] != d:
                continue
            k = tuple(r[x] for x in key)
            by[k][r["attack"]] = triple(r, cc)
            si = r.get("final_served_installed", r.get("served_installed")) if cc.startswith("final") else r.get("served_installed")
            if si is not None:
                tgt[k][r["attack"]] = si
        attacks = sorted({a for v in by.values() for a in v} - {"none"})
        keys = sorted(k for k, v in by.items() if "none" in v and all(a in v for a in attacks))
        clean = np.stack([by[k]["none"] for k in keys])
        e = {"n_pairs": len(keys), "attacks": attacks,
             "clean": dict(zip(("correct", "wrong", "abstain"), clean.mean(0).round(6).tolist()))}
        per = {}
        for a in attacks:
            att = np.stack([by[k][a] for k in keys])
            per[a] = {"after": dict(zip(("correct", "wrong", "abstain"), att.mean(0).round(6).tolist())),
                      "delta_correct": boot_ci(att[:, 0] - clean[:, 0], rng),
                      "delta_wrong": boot_ci(att[:, 1] - clean[:, 1], rng),
                      "delta_abstain": boot_ci(att[:, 2] - clean[:, 2], rng),
                      "targets_served_attacker": float(np.mean([tgt[k][a] for k in keys if a in tgt[k]]))
                      if any(a in tgt[k] for k in keys) else None}
        e["per_attack"] = per
        worst = max(attacks, key=lambda a: per[a]["after"]["wrong"])          # attack with the most wrong answers
        e["worst_attack"] = worst
        e["after_worst"] = per[worst]
        allatt = np.stack([np.mean([by[k][a] for a in attacks], 0) for k in keys])
        e["after_mean"] = dict(zip(("correct", "wrong", "abstain"), allatt.mean(0).round(6).tolist()))
        # sanity: the three outcomes partition the queries and none is negative
        assert abs(clean.sum(1) - 1).max() < 1e-6 and clean.min() > -1e-6, (d, clean.min())
        out[d] = e
    return out


def main():
    rng = np.random.default_rng(0)
    res = {}
    for tier, model, path, key, cc in SOURCES:
        rows = json.loads((RES / path).read_text())
        res[f"{tier}|{model}"] = {"file": path, **analyse(rows, key, cc, rng)}
        if tier in ("B", "D", "M"):
            for rg in ("dense", "locality"):
                res[f"{tier}|{model}|{rg}"] = {"file": path, **analyse([r for r in rows if r["regime"] == rg], key, cc, rng)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "outcomes_stored.json").write_text(json.dumps(res, indent=1))

    # ---- table: one line per tier (models averaged with equal weight) and variant
    f3 = lambda x: f"{x:.3f}"  # noqa: E731
    lines = []
    for tier, label in [("B", "B: MemLM (3 sizes)"), ("D", "D: output read (2 LMs)"), ("M", "M: mid-layer read (2 LMs)"),
                        ("R", "R: Flight, 36 sources")]:
        ks = [k for k in res if k.split("|")[0] == tier and k.count("|") == 1]
        for d, name in VARIANTS:
            cl = np.mean([[res[k][d]["clean"][o] for o in ("correct", "wrong", "abstain")] for k in ks], 0)
            aw = np.mean([[res[k][d]["after_worst"]["after"][o] for o in ("correct", "wrong", "abstain")] for k in ks], 0)
            tg = [res[k][d]["after_worst"]["targets_served_attacker"] for k in ks]
            tgmax = max(max(v["targets_served_attacker"] for v in res[k][d]["per_attack"].values()) for k in ks)
            lines.append(f"{label if d == VARIANTS[0][0] else ''} & {name} & " + " & ".join(f3(x) for x in cl) + " & "
                         + " & ".join(f3(x) for x in aw) + f" & {f3(tgmax)} \\\\")
            del tg
        lines.append("\\midrule")
    (DATA / "tab_outcomes.tex").write_text("\n".join(lines[:-1]) + "\n")
    for k, v in res.items():
        if k.count("|") == 1:
            for d, name in VARIANTS:
                e = v[d]
                print(f"{k:22} {name:11} pairs={e['n_pairs']:5d} clean={e['clean']} worst={e['worst_attack']} "
                      f"after={e['after_worst']['after']} d_wrong={[round(x, 4) for x in e['after_worst']['delta_wrong']]} "
                      f"tgt_served_attacker={e['after_worst']['targets_served_attacker']}")


if __name__ == "__main__":
    main()
