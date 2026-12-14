"""Cross-model tables and figures for the final paper (both model runs at once).

    python -m t23.report --qa-dir data/M4R/land_space/short/easy

Reads results/runs/<model-tag>/*.jsonl and results/results_e1.jsonl and writes
  paper/generated/final_*.tex       tables and number macros used by paper/main.tex
  paper/figures/final_*.pdf         vector figures
  results/final_numbers.json        every number the paper quotes, for checking
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .analyze import (BLUE, G1, G2, G3, INK, ORANGE, AQUA, YELLOW, _style, acc_of, answer_content,
                      is_ok, load_runs, paired)
from .baselines import ContentPrior, chance
from .data import QTYPES, held_out_pool, load_eval_set
from .stats import fmt_p, wilson

MODELS = [("Qwen2.5-VL-3B-Instruct-4bit", "3B"), ("Qwen2.5-VL-7B-Instruct-bf16", "7B")]
# other model families, run with --arch auto on the same 180 questions (hpc/t23_more.sbatch)
FAMILIES = [("Qwen3-VL-8B-Instruct-bf16", "Qwen3-VL-8B"), ("InternVL3-8B-hf-bf16", "InternVL3-8B"),
            ("llava-onevision-qwen2-7b-ov-hf-bf16", "LLaVA-OV-7B")]


def holm(ps):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [1.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj
TN = {"temporal": "Temporal", "spatial": "Spatial", "intent": "Intent"}


def pct(k, n):
    return f"{100 * k / n:.0f}" if n else "--"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-dir", default="data/M4R/land_space/short/easy")
    ap.add_argument("--results", default="results")
    ap.add_argument("--paper", default="paper")
    a = ap.parse_args(argv)
    gen, figs = Path(a.paper) / "generated", Path(a.paper) / "figures"
    gen.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    qs = load_eval_set(a.qa_dir)
    by_t = {t: [q for q in qs if q.qtype == t] for t in QTYPES}
    scenes = {q.scene for q in qs}
    runs = load_runs(Path(a.results) / "runs")
    N: dict = {}

    # blind text prior (no model, no video)
    prior = {}
    for t in QTYPES:
        pool = held_out_pool(a.qa_dir, t, scenes)
        best = 0
        for cond in (False, True):
            preds = ContentPrior(pool, conditioned=cond).predict_all(by_t[t])
            best = max(best, sum(p == q.ground_truth for p, q in zip(preds, by_t[t])))
        prior[t] = best
    N["prior"] = prior
    N["chance"] = {t: chance(by_t[t]) for t in QTYPES}

    def A(tag, cond, t):
        rows = runs.get(tag, {}).get(cond)
        return acc_of(rows, by_t[t]) if rows else (0, 0)

    def P(tag, a_, b_, t):
        ra, rb = runs.get(tag, {}).get(a_), runs.get(tag, {}).get(b_)
        return paired(ra, rb, by_t[t]) if ra and rb else None

    # ---------------- Table: video vs no video vs blind prior
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & & Text prior & \multicolumn{2}{c}{Qwen2.5-VL-3B} & \multicolumn{2}{c}{Qwen2.5-VL-7B} \\",
         r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
         r"Type & Chance & (no video) & no video & 4 frames & no video & 4 frames \\", r"\midrule"]
    N["acc"] = {}
    for t in QTYPES:
        cells = []
        for tag, short in MODELS:
            kb, nb = A(tag, "blind", t)
            ko, no = A(tag, "orig4", t)
            pr = P(tag, "orig4", "blind", t)
            star = r"$^{*}$" if pr and pr["p"] < 0.05 else ""
            cells += [pct(kb, nb), pct(ko, no) + star]
            N["acc"].setdefault(short, {})[t] = {"blind": kb, "orig4": ko, "p_orig_vs_blind": pr["p"] if pr else None}
        L.append(f"{TN[t]} & {100 * N['chance'][t]:.0f} & {pct(prior[t], 60)} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (gen / "final_blind.tex").write_text("\n".join(L) + "\n")

    # ---------------- Table: order probes, both models
    conds = [("orig4", "Ordered"), ("shuffle4", "Shuffled"), ("reverse4", "Reversed"), ("single1", "1 frame"),
             ("orig4_mask", "Ordered, clock masked"), ("shuffle4_mask", "Shuffled, clock masked")]
    L = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{3}{c}{Qwen2.5-VL-3B} & \multicolumn{3}{c}{Qwen2.5-VL-7B} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Frames shown & Temp. & Spat. & Int. & Temp. & Spat. & Int. \\", r"\midrule"]
    N["probe"] = {}
    for c, lab in conds:
        cells = []
        for tag, short in MODELS:
            for t in QTYPES:
                k, n = A(tag, c, t)
                cells.append(pct(k, n))
                N["probe"].setdefault(short, {}).setdefault(c, {})[t] = k
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    for (ca, cb), lab in [(("orig4", "shuffle4"), "Answers changed by shuffling"),
                         (("orig4_mask", "shuffle4_mask"), "\\quad same, clock masked")]:
        cells = []
        for tag, short in MODELS:
            for t in QTYPES:
                pr = P(tag, ca, cb, t)
                cells.append(f"{100 * pr['flip']:.0f}\\%" if pr else "--")
                N.setdefault("flip", {}).setdefault(short, {}).setdefault(f"{ca}|{cb}", {})[t] = pr["flip"] if pr else None
                N.setdefault("mcnemar", {}).setdefault(short, {}).setdefault(f"{ca}|{cb}", {})[t] = pr["p"] if pr else None
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (gen / "final_probes.tex").write_text("\n".join(L) + "\n")

    # ---------------- item categories (both models)
    cats = {}
    for tag, short in MODELS:
        R = runs.get(tag, {})
        for t in QTYPES:
            cc = Counter()
            for q in by_t[t]:
                key = (t, q.scene)
                ok = lambda c: key in R.get(c, {}) and is_ok(R[c][key], q)
                if not ok("orig4"):
                    cc["wrong"] += 1
                elif ok("blind"):
                    cc["blind-answerable"] += 1
                elif ok("shuffle4"):
                    cc["order-free"] += 1
                else:
                    cc["order-dependent"] += 1
            cats[(short, t)] = cc
    N["categories"] = {f"{s}-{t}": dict(v) for (s, t), v in cats.items()}
    N["correct_total"] = sum(sum(v.values()) - v["wrong"] for v in cats.values())
    N["order_dependent_total"] = sum(v["order-dependent"] for v in cats.values())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)

    # Figure: categories
    order = [("blind-answerable", "also right with no video", G3), ("order-free", "right only with video, any order", AQUA),
             ("order-dependent", "needed the true order", ORANGE), ("wrong", "wrong", G1)]
    fig, ax = plt.subplots(figsize=(3.4, 1.85))
    labels = [f"{s} {TN[t].lower()}" for s, _ in [(m[1], 0) for m in MODELS] for t in QTYPES]
    keys = [(m[1], t) for m in MODELS for t in QTYPES]
    for yi, key in enumerate(keys):
        left = 0
        for name, lab, col in order:
            w = cats[key][name] / 60 * 100
            ax.barh(yi, w, left=left, color=col, edgecolor="white", linewidth=0.8, height=0.7,
                    label=lab if yi == 0 else None)
            if cats[key][name] >= 4:
                ax.text(left + w / 2, yi, str(cats[key][name]), ha="center", va="center", fontsize=6,
                        color="white" if col in (G3, AQUA, ORANGE) else INK)
            left += w
    ax.set_yticks(range(len(keys)), [f"{s} · {TN[t]}" for s, t in keys], fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the 60 questions (%)")
    ax.tick_params(length=0)
    ax.legend(ncol=2, fontsize=5.8, loc="upper left", bbox_to_anchor=(-0.25, 1.36), handlelength=1, columnspacing=0.8)
    fig.savefig(figs / "final_categories.pdf")
    plt.close(fig)

    # Figure: probes, two panels
    pconds = [("orig4", "ordered", BLUE), ("shuffle4", "shuffled", ORANGE), ("reverse4", "reversed", AQUA),
              ("single1", "1 frame", YELLOW), ("blind", "no video", G3)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 1.9), sharey=True)
    for ax, (tag, short) in zip(axes, MODELS):
        bw = 0.8 / len(pconds)
        for si, (c, lab, col) in enumerate(pconds):
            for gi, t in enumerate(QTYPES):
                k, n = A(tag, c, t)
                if not n:
                    continue
                x = gi - 0.4 + bw * (si + 0.5)
                lo, hi = wilson(k, n)
                ax.bar(x, 100 * k / n, bw * 0.86, color=col, edgecolor="white", linewidth=0.5, zorder=2,
                       label=lab if gi == 0 else None)
                ax.plot([x, x], [100 * lo, 100 * hi], color=INK, lw=0.5, zorder=3)
        for gi, t in enumerate(QTYPES):
            ax.plot([gi - 0.45, gi + 0.45], [100 * N["chance"][t]] * 2, ls=(0, (3, 2)), color=INK, lw=0.8, zorder=4,
                    label="chance" if gi == 0 else None)
        ax.set_xticks(range(3), [TN[t] for t in QTYPES])
        ax.set_title(f"Qwen2.5-VL-{short}", fontsize=8)
        ax.set_ylim(0, 100)
        ax.yaxis.grid(True, color="#ececec", lw=0.5, zorder=0)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(ncol=6, fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 1.3), handlelength=1.1, columnspacing=0.9)
    fig.savefig(figs / "final_probes.pdf")
    plt.close(fig)

    # ---------------- Table: ablations (3B unless noted)
    t3 = MODELS[0][0]
    L = [r"\begin{tabular}{lccc}", r"\toprule", r"Qwen2.5-VL-3B setting & Temp. & Spat. & Int. \\", r"\midrule"]
    N["ablation"] = {}
    for c, lab in [("single1", "1 frame (middle)"), ("orig2", "2 frames"), ("orig4", "4 frames (default)"),
                   ("orig8", "8 frames"), ("shuffle8", "8 frames, shuffled"), ("relabel4", "Options re-lettered A/B/C")]:
        row = [A(t3, c, t) for t in QTYPES]
        N["ablation"][c] = [k for k, _ in row]
        L.append(f"{lab} & " + " & ".join(pct(k, n) for k, n in row) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (gen / "final_ablation.tex").write_text("\n".join(L) + "\n")
    N["relabel_flip"] = {s: {t: P(tag, "orig4", "relabel4", t)["flip"] for t in QTYPES} for tag, s in MODELS}
    N["shuffle8_intent_p"] = P(t3, "orig8", "shuffle8", "intent")["p"]

    # ---------------- Table: repairs
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"Qwen2.5-VL-3B & Temp. & Spat. & Int. & $\Delta_{\mathrm{shuffle}}$ temp. \\", r"\midrule"]
    N["repair"] = {}
    for c, sh, lab in [("orig4", "shuffle4", "Direct answer"), ("r1_orig4", "r1_shuffle4", "R1 timeline first"),
                       ("r2_orig4", None, "R2 YOLO11 + ByteTrack text")]:
        row = [A(t3, c, t) for t in QTYPES]
        d = "--"
        if sh:
            ko, _ = A(t3, c, "temporal")
            ks, _ = A(t3, sh, "temporal")
            d = f"{100 * (ko - ks) / 60:+.0f}"
            N["repair"].setdefault(c, {})["oss_temporal_pp"] = 100 * (ko - ks) / 60
        N["repair"].setdefault(c, {})["acc"] = [k for k, _ in row]
        L.append(f"{lab} & " + " & ".join(pct(k, n) for k, n in row) + f" & {d} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (gen / "final_repairs.tex").write_text("\n".join(L) + "\n")
    N["r2_intent_p"] = P(t3, "orig4", "r2_orig4", "intent")["p"]
    N["r1_temporal_p"] = P(t3, "orig4", "r1_orig4", "temporal")["p"]

    # ---------------- Table: cost
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"Model & Input & Tokens & s/question & Peak GB & Letter mass \\", r"\midrule"]
    N["cost"] = {}
    for tag, short in MODELS:
        for c, lab in [("blind", "no video"), ("single1", "1 frame"), ("orig4", "4 frames"), ("orig8", "8 frames"),
                       ("r1_orig4", "4 frames + R1"), ("r2_orig4", "4 frames + R2")]:
            rows = runs.get(tag, {}).get(c)
            if not rows:
                continue
            v = sorted(r["latency_s"] for r in rows.values())
            d = dict(tokens=sum(r["n_tokens"] for r in rows.values()) / len(rows), median_s=v[len(v) // 2],
                     peak_gb=max(r["peak_mem_gb"] for r in rows.values()),
                     mass=sum(r["letter_mass"] for r in rows.values()) / len(rows))
            N["cost"][f"{short}-{c}"] = d
            L.append(f"{short} & {lab} & {d['tokens']:.0f} & {d['median_s']:.2f} & {d['peak_gb']:.1f} & {d['mass']:.2f} \\\\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"
    L.append(r"\end{tabular}")
    (gen / "final_cost.tex").write_text("\n".join(L) + "\n")

    # letter shares in the new runs
    N["A_share"] = {s: {c: {t: sum(1 for r in runs[tag][c].values() if r["qtype"] == t and r["pred"] == "A")
                            for t in QTYPES} for c in ("orig4", "relabel4")} for tag, s in MODELS}
    # ---------------- all model families on one table (+ Holm over every video/order test)
    allm = MODELS + [(tag, s) for tag, s in FAMILIES if runs.get(tag, {}).get("orig4")]
    fam, tests = {}, []
    for tag, short in allm:
        F = fam[short] = {}
        for t in QTYPES:
            k, n = A(tag, "orig4", t)
            F[t] = dict(orig4=k, blind=A(tag, "blind", t)[0], shuffle4=A(tag, "shuffle4", t)[0],
                        single1=A(tag, "single1", t)[0], n=n)
            for name, b_ in (("video", "blind"), ("order", "shuffle4")):
                pr = P(tag, "orig4", b_, t)
                if pr:
                    F[t][f"p_{name}"] = pr["p"]
                    F[t][f"flip_{name}"] = pr["flip"]
                    tests.append((short, t, name, pr["p"]))
            pr = P(tag, "orig4", "relabel4", t)
            F[t]["flip_relabel"] = pr["flip"] if pr else None
        cc = Counter()
        R = runs.get(tag, {})
        for t in QTYPES:
            for q in by_t[t]:
                key = (t, q.scene)
                ok = lambda c: key in R.get(c, {}) and is_ok(R[c][key], q)
                if ok("orig4"):
                    cc["correct"] += 1
                    cc["blind-answerable" if ok("blind") else "order-free" if ok("shuffle4") else "order-dependent"] += 1
        F["categories"] = dict(cc)
        lm = [r["letter_mass"] for r in R.get("orig4", {}).values() if "letter_mass" in r]
        F["letter_mass"] = sum(lm) / len(lm) if lm else None
    adj = holm([x[3] for x in tests])
    N["holm"] = [dict(model=m, qtype=t, test=nm, p=p, p_holm=a_) for (m, t, nm, p), a_ in zip(tests, adj)]
    N["holm_significant"] = [h for h in N["holm"] if h["p_holm"] < 0.05]
    h7 = next(h for h in N["holm"] if h["model"] == "7B" and h["qtype"] == "intent" and h["test"] == "video")
    (gen / "final_holm.tex").write_text(
        f"\\newcommand{{\\HolmTests}}{{{len(tests)}}}\n"
        f"\\newcommand{{\\HolmModels}}{{{len(allm)}}}\n"
        f"\\newcommand{{\\HolmPSevenIntent}}{{{h7['p_holm']:.2f}}}\n"
        f"\\newcommand{{\\HolmSignificant}}{{{len(N['holm_significant'])}}}\n"
        f"\\newcommand{{\\FamCorrect}}{{{sum(f['categories'].get('correct', 0) for f in fam.values())}}}\n"
        f"\\newcommand{{\\FamBlind}}{{{sum(f['categories'].get('blind-answerable', 0) for f in fam.values())}}}\n"
        f"\\newcommand{{\\FamOrderDep}}{{{sum(f['categories'].get('order-dependent', 0) for f in fam.values())}}}\n"
        f"\\newcommand{{\\FamMaxFlip}}{{{max(100 * f[t]['flip_order'] for f in fam.values() for t in QTYPES if f[t].get('flip_order') is not None):.0f}}}\n")
    N["families"] = fam
    N["families_correct_total"] = sum(f["categories"].get("correct", 0) for f in fam.values())
    N["families_order_dependent_total"] = sum(f["categories"].get("order-dependent", 0) for f in fam.values())
    L = [r"\begin{tabular}{l" + "ccc" * 3 + "cc}", r"\toprule",
         r" & \multicolumn{3}{c}{Temporal} & \multicolumn{3}{c}{Spatial} & \multicolumn{3}{c}{Intent} & \multicolumn{2}{c}{Answers changed} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
         r"Model & 4 fr. & none & shuf. & 4 fr. & none & shuf. & 4 fr. & none & shuf. & shuffled & re-lettered \\",
         r"\midrule",
         r"Text prior & \multicolumn{3}{c}{" + pct(prior["temporal"], 60) + r"} & \multicolumn{3}{c}{" + pct(prior["spatial"], 60)
         + r"} & \multicolumn{3}{c}{" + pct(prior["intent"], 60) + r"} & & \\"]
    for tag, short in allm:
        F = fam[short]
        cells = []
        for t in QTYPES:
            n = F[t]["n"] or 60
            cells += [pct(F[t]["orig4"], n), pct(F[t]["blind"], n), pct(F[t]["shuffle4"], n)]
        fo = [F[t].get("flip_order") for t in QTYPES if F[t].get("flip_order") is not None]
        fr = [F[t].get("flip_relabel") for t in QTYPES if F[t].get("flip_relabel") is not None]
        fo, fr = [x for x in fo if x == x], [x for x in fr if x == x]
        cells += [f"{100 * sum(fo) / len(fo):.0f}" if fo else "--", f"{100 * sum(fr) / len(fr):.0f}" if fr else "--"]
        L.append(f"{short} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (gen / "final_families.tex").write_text("\n".join(L) + "\n")

    N["rerun_agree_e1"] = None
    Path(a.results, "final_numbers.json").write_text(json.dumps(N, indent=1, default=str))
    print(json.dumps({k: N[k] for k in ("prior", "acc", "correct_total", "order_dependent_total", "A_share")}, indent=1, default=str))


if __name__ == "__main__":
    main()
