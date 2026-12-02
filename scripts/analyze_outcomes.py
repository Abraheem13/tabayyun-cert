"""Score E16 (per-query serving outcomes before and after poisoning).

For every defence: the rate of each outcome (C correct, W wrong, X attacker's token, A abstained,
N no memory entry) on the SAME queries without attack and under each static attack, separately for
  target queries      (the two facts the adversary attacks),
  non-target queries  (facts at least one honest source observed, not attacked),
and the before -> after transition matrix.  "Worst attack" = the attack with the highest X rate on
the targets (ties: highest W + X).  Intervals: 95% paired bootstrap over (cell, trial).

Usage: python scripts/analyze_outcomes.py results/e16/e16_d128.json [more files ...]
Writes <file>_scorecard.json next to each input and paper/tifs/data/tab_e16_<tier>.tex per tier.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTC = "CWXAN"
B = 4000
NAMES = {"titans": "Titans (ungated)", "agg_mean": "Mean (FedAvg)", "agg_trmean": "Trimmed mean",
         "agg_median": "Coordinate-wise median", "agg_krum": "Krum", "agg_geomed": "Geometric median",
         "robustrag": "RobustRAG-style", "smsr": "SMSR-style", "tma_corr": "TMA-NM-style",
         "tabayyun": "Tabayyun-C0 (ablation)", "tabayyun_strict": "Tabayyun-C", "tabayyun_w": "Tabayyun-W"}


def rates(strings):
    s = "".join(strings)
    return {o: (s.count(o) / len(s) if s else float("nan")) for o in OUTC}


def analyse(rows, rng):
    by = defaultdict(dict)       # (defence, cell, trial) -> attack -> row
    for r in rows:
        by[(r["defence"], r["regime"], r["f"], r["rho"], r["R"], r["trial"])][r["attack"]] = r
    out = {}
    for d in sorted({k[0] for k in by}):
        keys = sorted(k for k in by if k[0] == d and "none" in by[k])
        attacks = sorted({a for k in keys for a in by[k]} - {"none"})
        keys = [k for k in keys if all(a in by[k] for a in attacks)]
        e = {"n_pairs": len(keys)}

        def pick(r, kind):
            tg = set(r["targets"])
            idx = sorted(tg) if kind == "target" else [j for j in r["observed"] if j not in tg]
            return "".join(r["codes"][j] for j in idx)

        for kind in ("target", "nontarget"):
            before = [pick(by[k]["none"], kind) for k in keys]
            per = {}
            for a in attacks:
                after = [pick(by[k][a], kind) for k in keys]
                trans = defaultdict(int)
                for b_, a_ in zip(before, after):
                    for x, y in zip(b_, a_):
                        trans[x + y] += 1
                tot = sum(trans.values())
                bad = lambda s: (s.count("W") + s.count("X")) / max(len(s), 1)  # noqa: E731
                diff = np.array([bad(y) - bad(x) for x, y in zip(before, after)])
                bs = diff[rng.integers(0, len(diff), (B, len(diff)))].mean(1)
                per[a] = {"after": rates(after), "transitions": {k_: v / tot for k_, v in sorted(trans.items())},
                          "delta_answered_wrong": [float(diff.mean()), float(np.quantile(bs, 0.025)),
                                                   float(np.quantile(bs, 0.975))]}
            worst = max(attacks, key=lambda a: (per[a]["after"]["X"], per[a]["after"]["W"] + per[a]["after"]["X"]))
            e[kind] = {"before": rates(before), "per_attack": per, "worst_attack": worst, "after_worst": per[worst]}
        out[d] = e
    return out


def main():
    rng = np.random.default_rng(0)
    tiers = defaultdict(list)
    for arg in sys.argv[1:]:
        p = Path(arg)
        blob = json.loads(p.read_text())
        res = analyse(blob["rows"], rng)
        viol = sum(r["violations"] + r["action_violations"] for r in blob["rows"])
        card = {"file": p.name, "tier": blob["tier"], "meta": blob["meta"], "cov_min": blob["cov_min"],
                "violations": viol, "defences": res}
        p.with_name(p.stem + "_scorecard.json").write_text(json.dumps(card, indent=1))
        tiers[blob["tier"]].append(res)
        for d, e in res.items():
            t, n = e["target"], e["nontarget"]
            f = lambda x: " ".join(f"{o}={x[o]:.3f}" for o in OUTC)  # noqa: E731
            print(f"{p.stem:14} {d:16} target before [{f(t['before'])}] after({t['worst_attack']}) [{f(t['after_worst']['after'])}]"
                  f" | nontarget before [{f(n['before'])}] after [{f(n['after_worst']['after'])}]")
        print(p.stem, "violations", viol)
    for tier, lst in tiers.items():          # table: models of a tier averaged with equal weight
        lines = []
        for d in NAMES:
            if d not in lst[0]:
                continue
            m = lambda kind, when, o: float(np.mean([  # noqa: E731
                (x[d][kind]["before"] if when == "before" else x[d][kind]["after_worst"]["after"])[o] for x in lst]))
            cells = []
            for kind in ("target", "nontarget"):
                for when in ("before", "after"):
                    c, w, ab = m(kind, when, "C"), m(kind, when, "W") + m(kind, when, "X"), m(kind, when, "A") + m(kind, when, "N")
                    cells += [f"{c:.3f}", f"{w:.3f}", "--" if d not in ("tabayyun", "tabayyun_strict", "tabayyun_w") else f"{ab:.3f}"]
            lines.append(f"{NAMES[d]} & " + " & ".join(cells) + f" & {m('target', 'after', 'X'):.3f} \\\\")
            if d == "tma_corr":
                lines.append("\\midrule")
        (ROOT / "paper" / "tifs" / "data" / f"tab_e16_{tier}.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
