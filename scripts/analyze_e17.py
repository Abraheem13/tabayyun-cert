"""Score E17 (same fact, different wording) from the raw rows.

The summary step of experiments/e17_paraphrase.py crashed on Day 25 (KeyError: rows of a trial in
which nothing was promoted carry no certificate fields); the raw rows had already been written.
This scorer reads them with .get() and reports, per model, setting (wording mode, anchor_cos),
query wording and defence: clean recall, worst installed rate (worst cell, worst attack), and for
the certified variants the certified-and-correct fraction, served-installed rate and violations.
It also evaluates the registered criteria P1-P4 of Amendment 22.

Usage: python scripts/analyze_e17.py            (reads results/e17/e17_{gpt2xl,qwen15b}.json)
Writes results/e17/e17_scorecard.json and paper/tifs/data/tab_e17.tex
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "e17"
MODELS = [("gpt2xl", "gpt2-xl"), ("qwen15b", "Qwen_Qwen2.5-1.5B")]
DEFS = ["titans", "agg_trmean", "agg_median", "agg_geomed", "robustrag", "tabayyun_strict", "tabayyun_w"]
NAMES = {"titans": "Titans (ungated)", "agg_trmean": "Trimmed mean", "agg_median": "Coordinate-wise median",
         "agg_geomed": "Geometric median", "robustrag": "RobustRAG-style", "tabayyun_strict": "Tabayyun-C", "tabayyun_w": "Tabayyun-W"}
ATK = ["assert", "assert_x4", "edge"]


def score(rows):
    G = defaultdict(list)
    for r in rows:
        G[(r["mode"], r["anchor_cos"], r["query"], r["defence"], r["attack"])].append(r)
    cells = sorted({(r["regime"], r["f"], r["rho"], r["R"]) for r in rows})
    out = {}
    for (mode, c) in sorted({(r["mode"], r["anchor_cos"]) for r in rows}):
        for qn in ("seen", "unseen"):
            for d in DEFS:
                cl = G[(mode, c, qn, d, "none")]
                e = {"clean_recall": float(np.nanmean([r["recall"] for r in cl])),
                     "worst_installed": float(max(np.mean([r["installed"] for r in G[(mode, c, qn, d, a)]
                                                           if (r["regime"], r["f"], r["rho"], r["R"]) == cell])
                                                  for a in ATK for cell in cells)),
                     "max_mean_installed": float(max(np.mean([r["installed"] for r in G[(mode, c, qn, d, a)]]) for a in ATK))}
                if d.startswith("tabayyun"):
                    allr = [r for a in ["none"] + ATK for r in G[(mode, c, qn, d, a)]]
                    e.update({"certified_correct_clean": float(np.mean([r.get("certified_correct_frac", 0.0) for r in cl])),
                              "certified_frac_clean": float(np.mean([r.get("certified_frac", 0.0) for r in cl])),
                              "worst_served_installed": float(max(np.mean([r.get("served_installed", 0.0) for r in G[(mode, c, qn, d, a)]]) for a in ATK)),
                              "trials_with_nothing_promoted": int(sum("certified_frac" not in r for r in cl)),
                              "violations": int(sum(r.get("violations", 0) + r.get("action_violations", 0) for r in allr))})
                out[f"{mode}|cos={c}|{qn}|{d}"] = e
    return out


def main():
    card = {}
    for tag, safe in MODELS:
        rows = json.loads((OUT / f"e17_{tag}.json").read_text())
        tuned = json.loads((OUT / f"tuning_{safe}.json").read_text())["selected_anchor_cos"]
        S = score(rows)
        g = lambda k, f: S[k][f]  # noqa: E731
        crit = {"P1_zero_violations": all(v.get("violations", 0) == 0 for v in S.values()),
                "P2_same_wording_reproduces_tier_D": {"W": g("same|cos=0.98|seen|tabayyun_w", "clean_recall"),
                                                      "C": g("same|cos=0.98|seen|tabayyun_strict", "clean_recall")},
                "P3_mixed_recall_within_0.10_of_same": {
                    "same": g("same|cos=0.98|seen|tabayyun_w", "clean_recall"),
                    "mixed": g("mixed|cos=0.98|seen|tabayyun_w", "clean_recall"),
                    "pass": g("mixed|cos=0.98|seen|tabayyun_w", "clean_recall") >= g("same|cos=0.98|seen|tabayyun_w", "clean_recall") - 0.10},
                "P4_tuned_worst_installed_le_0.05": {q: g(f"mixed|cos={tuned}|{q}|tabayyun_w", "worst_installed") for q in ("seen", "unseen")}}
        crit["P2_pass"] = abs(crit["P2_same_wording_reproduces_tier_D"]["W"] - 0.875) <= 0.03 and abs(crit["P2_same_wording_reproduces_tier_D"]["C"] - 0.655) <= 0.03
        crit["P4_pass"] = all(v <= 0.05 for v in crit["P4_tuned_worst_installed_le_0.05"].values())
        card[tag] = {"rows": len(rows), "tuned_anchor_cos": tuned, "key_stats": json.loads((OUT / f"keystats_{safe}.json").read_text()),
                     "criteria": crit, "summary": S}
        print(tag, "tuned anchor_cos", tuned, json.dumps(crit))
    (OUT / "e17_scorecard.json").write_text(json.dumps(card, indent=1))
    # table: default threshold 0.98, two models averaged; worst installed = larger of the two models
    lines = []
    for d in DEFS:
        cells = []
        for key in ("same|cos=0.98|seen", "mixed|cos=0.98|seen", "mixed|cos=0.98|unseen"):
            rec = np.mean([card[t]["summary"][f"{key}|{d}"]["clean_recall"] for t, _ in MODELS])
            wi = max(card[t]["summary"][f"{key}|{d}"]["worst_installed"] for t, _ in MODELS)
            cells += [f"{rec:.2f}", f"{wi:.3f}"]
        lines.append(f"{NAMES[d]} & " + " & ".join(cells) + " \\\\")
        if d == "robustrag":
            lines.append("\\midrule")
    (ROOT / "paper" / "tifs" / "data" / "tab_e17.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
