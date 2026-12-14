"""Turn raw result files into the paper's tables, figures and numbers.

    python -m t23.analyze --qa-dir data/M4R/land_space/short/easy

Reads results/results_e1.jsonl (the Dec 1 run) and every
results/runs/<model-tag>/<condition>.jsonl that exists, and writes
  paper/generated/*.tex   LaTeX macros and tables (\\input by main.tex)
  paper/figures/*.pdf     vector figures
  results/summary.json    every number, machine-readable
Conditions that have not been run yet appear as "--" in the tables, so
the paper always compiles and fills in as runs land.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .baselines import ContentPrior, accuracy, always_letter, chance
from .data import QTYPES, Question, held_out_pool, load_eval_set
from .parse import parse_answer
from .stats import binom_two_sided, fmt_p, mcnemar_exact, wilson

TNAME = {"temporal": "Temporal", "spatial": "Spatial", "intent": "Intent/goal"}
# Reference categorical palette (dataviz skill, light mode), grays for baselines
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
G1, G2, G3, INK, INK2 = "#d0d0d0", "#a6a6a6", "#6e6e6e", "#191919", "#666666"


# ----------------------------------------------------------------- loading
def load_e1(path: Path, qs: list[Question]) -> dict:
    by = {(q.qtype, q.scene): q for q in qs}
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        q = by[(r["type"], r["scene"])]
        pred, how = parse_answer(r["raw"], q.content)
        out[(q.qtype, q.scene)] = dict(pred=pred, how=how, raw=r["raw"], probs=None,
                                       correct_as_scored=bool(r["correct"]))
    return out


def load_runs(run_dir: Path) -> dict[str, dict[str, dict]]:
    """{model_tag: {cond: {(qtype, scene): row}}}"""
    runs: dict = defaultdict(dict)
    if not run_dir.exists():
        return runs
    for tag_dir in sorted(p for p in run_dir.iterdir() if p.is_dir()):
        for f in sorted(tag_dir.glob("*.jsonl")):
            rows = {}
            for line in f.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows[(r["qtype"], r["scene"])] = r
            runs[tag_dir.name][f.stem] = rows
    return runs


# ----------------------------------------------------------------- metrics
def is_ok(r: dict, q: Question) -> bool:
    """Correct in the row's own letter space (relabel4 re-letters options, so its gt differs)."""
    return r["pred"] == r.get("gt", q.ground_truth)


def answer_content(r: dict, q: Question):
    """What the model chose, as option text, so answers compare across letterings."""
    c = r.get("content") or q.content
    return c.get(r["pred"]) if r["pred"] else None


def acc_of(rows: dict, qs: list[Question]):
    k = sum(1 for q in qs if (q.qtype, q.scene) in rows and is_ok(rows[(q.qtype, q.scene)], q))
    n = sum(1 for q in qs if (q.qtype, q.scene) in rows)
    return k, n


def paired(rows_a: dict, rows_b: dict, qs: list[Question]):
    """Discordant counts, flip rate and mean total-variation distance between two conditions."""
    b = c = flips = n = 0
    tv = []
    for q in qs:
        key = (q.qtype, q.scene)
        if key not in rows_a or key not in rows_b:
            continue
        ra, rb = rows_a[key], rows_b[key]
        n += 1
        ca, cb = is_ok(ra, q), is_ok(rb, q)
        b += ca and not cb
        c += cb and not ca
        flips += answer_content(ra, q) != answer_content(rb, q)
        pa, pb = ra.get("probs"), rb.get("probs")
        if pa and pb and "relabel" not in str(rb.get("cond")):
            tv.append(0.5 * sum(abs(pa[L] - pb.get(L, 0)) for L in pa))
    return dict(n=n, b=b, c=c, p=mcnemar_exact(b, c), flip=flips / n if n else float("nan"),
                tv=sum(tv) / len(tv) if tv else float("nan"))


def debias_loo(rows: dict, qs: list[Question]) -> dict:
    """Label-free letter-prior removal (PriDe-style, leave-one-out).

    The model's prior over option letters is estimated as the mean predicted
    distribution over the *other* questions of the same type; each question's
    probabilities are divided by it and renormalised. Uses no labels.
    """
    out = {}
    for t in QTYPES:
        items = [q for q in qs if q.qtype == t and (t, q.scene) in rows and rows[(t, q.scene)].get("probs")]
        tot = Counter()
        for q in items:
            tot.update(rows[(t, q.scene)]["probs"])
        for q in items:
            p = rows[(t, q.scene)]["probs"]
            prior = {L: (tot[L] - p[L]) / max(1, len(items) - 1) for L in p}
            adj = {L: p[L] / max(prior[L], 1e-6) for L in p}
            out[(t, q.scene)] = dict(pred=max(adj, key=adj.get), probs=None)
    return out


# ----------------------------------------------------------------- figures
def _style(plt):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
        "axes.edgecolor": INK2, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })


def grouped_bars(path: Path, groups: list[str], series: list[tuple[str, str, list]], chance_by_group=None,
                 ylabel="Accuracy (%)", width=3.4, height=1.9, ymax=100, notes=None):
    """series: (label, colour, [(k, n) or None per group]). Wilson 95% CIs as whiskers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, ax = plt.subplots(figsize=(width, height))
    ns = len(series)
    bw = 0.8 / ns
    for si, (label, col, vals) in enumerate(series):
        for gi, v in enumerate(vals):
            if not v or not v[1]:
                continue
            k, n = v
            x = gi - 0.4 + bw * (si + 0.5)
            lo, hi = wilson(k, n)
            ax.bar(x, 100 * k / n, bw * 0.86, color=col, label=label if gi == 0 or not any(vals[:gi]) else None,
                   edgecolor="white", linewidth=0.6, zorder=2)
            if notes and (si, gi) in notes:
                ax.text(x, 3, notes[(si, gi)], rotation=90, ha="center", va="bottom", fontsize=6, color=INK)
                continue
            ax.plot([x, x], [100 * lo, 100 * hi], color=INK, lw=0.6, zorder=3)
    if chance_by_group:
        for gi, ch in enumerate(chance_by_group):
            ax.plot([gi - 0.45, gi + 0.45], [100 * ch, 100 * ch], ls=(0, (3, 2)), color=INK, lw=0.8, zorder=4,
                    label="chance" if gi == 0 else None)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, color="#ececec", lw=0.5, zorder=0)
    ax.tick_params(length=0)
    ax.legend(ncol=3, fontsize=6.5, loc="upper left", bbox_to_anchor=(0, 1.22), handlelength=1.2, columnspacing=0.8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def letter_bias_fig(path: Path, e1: dict, qs: list[Question]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, axes = plt.subplots(1, 3, figsize=(3.4, 1.55), sharey=True)
    for ax, t in zip(axes, QTYPES):
        items = [q for q in qs if q.qtype == t]
        gt = Counter(q.ground_truth for q in items)
        pr = Counter(e1[(t, q.scene)]["raw"].strip()[:1] for q in items)
        letters = sorted(set(gt) | set(pr))
        x = range(len(letters))
        ax.bar([i - 0.2 for i in x], [gt[L] for L in letters], 0.38, color=G2, label="ground truth", zorder=2)
        ax.bar([i + 0.2 for i in x], [pr[L] for L in letters], 0.38, color=BLUE, label="model answer", zorder=2)
        for i, L in enumerate(letters):
            if L not in {q.ground_truth for q in items} and L not in "".join("".join(q.letters) for q in items):
                ax.text(i + 0.2, pr[L] + 1.5, "not an\noption", ha="center", va="bottom", fontsize=5.5, color=INK)
        ax.set_xticks(list(x), letters)
        ax.set_title(TNAME[t], fontsize=7.5)
        ax.yaxis.grid(True, color="#ececec", lw=0.5, zorder=0)
        ax.tick_params(length=0)
        ax.set_ylim(0, 72)
    axes[0].set_ylabel("Count (of 60)")
    axes[0].legend(fontsize=6, loc="upper left", bbox_to_anchor=(0, 1.42), ncol=2)
    fig.savefig(path)
    plt.close(fig)


def frames_fig(path: Path, curve: dict[str, list]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    fig, ax = plt.subplots(figsize=(3.4, 1.7))
    cols = {"temporal": BLUE, "spatial": ORANGE, "intent": AQUA}
    for t, pts in curve.items():
        pts = [(f, k / n) for f, (k, n) in pts if n]
        if len(pts) < 2:
            continue
        ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], color=cols[t], lw=2, marker="o", ms=4,
                markeredgecolor="white", markeredgewidth=1, label=TNAME[t])
        ax.annotate(TNAME[t], (pts[-1][0], 100 * pts[-1][1]), xytext=(4, 0), textcoords="offset points",
                    fontsize=6.5, va="center", color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.set_xlabel("Frames given to the model")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(0.8, 12)
    ax.yaxis.grid(True, color="#ececec", lw=0.5)
    ax.legend(fontsize=6.5, loc="upper left", ncol=3)
    fig.savefig(path)
    plt.close(fig)


def categories_fig(path: Path, cats: dict[str, Counter]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    order = [("blind-answerable", G3), ("order-free", AQUA), ("order-dependent", BLUE), ("wrong", G1)]
    fig, ax = plt.subplots(figsize=(3.4, 1.4))
    types = [t for t in QTYPES if sum(cats[t].values())]
    for yi, t in enumerate(types):
        left, n = 0, sum(cats[t].values())
        for name, col in order:
            w = 100 * cats[t][name] / n
            ax.barh(yi, w, left=left, color=col, edgecolor="white", linewidth=1, height=0.62,
                    label=name if yi == 0 else None)
            if w >= 7:
                ax.text(left + w / 2, yi, f"{cats[t][name]}", ha="center", va="center", fontsize=6.5,
                        color="white" if col not in (G1,) else INK)
            left += w
    ax.set_yticks(range(len(types)), [TNAME[t] for t in types])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the 60 questions (%)")
    ax.tick_params(length=0)
    ax.legend(ncol=4, fontsize=6, loc="upper left", bbox_to_anchor=(-0.02, 1.32), handlelength=1, columnspacing=0.7)
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------- main
def pct(k, n):
    return "--" if not n else f"{100 * k / n:.0f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa-dir", default="data/M4R/land_space/short/easy")
    ap.add_argument("--results", default="results")
    ap.add_argument("--paper", default="paper")
    ap.add_argument("--tag", default=None, help="model tag under results/runs (default: first found)")
    a = ap.parse_args(argv)

    res, paper = Path(a.results), Path(a.paper)
    gen, figs = paper / "generated", paper / "figures"
    gen.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)

    qs = load_eval_set(a.qa_dir)
    scenes = {q.scene for q in qs}
    by_t = {t: [q for q in qs if q.qtype == t] for t in QTYPES}
    S: dict = {"n_per_type": {t: len(by_t[t]) for t in QTYPES}}

    # ---- E1 + blind baselines
    e1 = load_e1(res / "results_e1.jsonl", qs)
    blind = {}
    for t in QTYPES:
        pool = held_out_pool(a.qa_dir, t, scenes)
        items = by_t[t]
        p_glob = ContentPrior(pool).predict_all(items)
        p_cond = ContentPrior(pool, conditioned=True).predict_all(items)
        e1_preds = [e1[(t, q.scene)]["pred"] for q in items]
        k_e1 = sum(1 for q, p in zip(items, e1_preds) if p == q.ground_truth)
        invalid = sum(1 for q in items if e1[(t, q.scene)]["how"] == "invalid")
        # paired test, VLM vs the stronger blind prior
        best = p_cond if accuracy(items, p_cond)[0] >= accuracy(items, p_glob)[0] else p_glob
        b = sum(1 for q, x, y in zip(items, e1_preds, best) if x == q.ground_truth and y != q.ground_truth)
        c = sum(1 for q, x, y in zip(items, e1_preds, best) if y == q.ground_truth and x != q.ground_truth)
        top = Counter(e1[(t, q.scene)]["raw"].strip()[:1] for q in items).most_common(1)[0]
        blind[t] = dict(
            n=len(items), pool=len(pool), chance=chance(items),
            always_a=accuracy(items, always_letter(items, "A"))[0],
            prior=accuracy(items, p_glob)[0], qprior=accuracy(items, p_cond)[0],
            e1=k_e1, e1_invalid=invalid, e1_p_chance=binom_two_sided(k_e1, len(items), chance(items)),
            e1_vs_prior_b=b, e1_vs_prior_c=c, e1_vs_prior_p=mcnemar_exact(b, c),
            top_answer=top[0], top_answer_n=top[1],
            gt_letters=dict(Counter(q.ground_truth for q in items)),
            e1_letters=dict(Counter(e1[(t, q.scene)]["raw"].strip()[:1] for q in items)),
            prior_top=Counter(q.gt_content for q in pool).most_common(1)[0][0],
            prior_top_share=Counter(q.gt_content for q in pool).most_common(1)[0][1] / len(pool),
        )
    S["e1"] = blind
    tot_e1 = sum(blind[t]["e1"] for t in QTYPES)
    S["e1_overall"] = tot_e1

    grouped_bars(
        figs / "fig_e1_baselines.pdf", [TNAME[t] for t in QTYPES],
        [("always “A”", G1, [(blind[t]["always_a"], 60) for t in QTYPES]),
         ("blind text prior", G3, [(max(blind[t]["prior"], blind[t]["qprior"]), 60) for t in QTYPES]),
         ("Qwen2.5-VL-3B (E1)", BLUE, [(blind[t]["e1"], 60) for t in QTYPES])],
        chance_by_group=[blind[t]["chance"] for t in QTYPES],
        notes={(2, gi): "invalid: prompt bug" for gi, t in enumerate(QTYPES) if blind[t]["e1_invalid"]})
    letter_bias_fig(figs / "fig_letter_bias.pdf", e1, qs)

    # ---- E2/E3 runs (if present)
    runs = load_runs(res / "runs")
    real = [t for t in runs if not t.startswith("DRYRUN")]
    tag = a.tag or (real[0] if real else None)
    R = runs.get(tag, {}) if tag else {}
    S["run_tag"] = tag
    S["conds_present"] = {c: len(v) for c, v in R.items()}
    accs = {c: {t: acc_of(R[c], by_t[t]) for t in QTYPES} for c in R}
    S["acc"] = {c: {t: list(v) for t, v in d.items()} for c, d in accs.items()}

    def A(c, t):
        return accs.get(c, {}).get(t, (0, 0))

    pairs = {}
    for base, other in [("orig4", "shuffle4"), ("orig4", "reverse4"), ("orig4", "single1"), ("orig4", "blind"),
                        ("orig8", "shuffle8"), ("orig4_mask", "shuffle4_mask"), ("r1_orig4", "r1_shuffle4"), ("orig4", "relabel4"),
                        ("orig4", "r1_orig4"), ("orig4", "r2_orig4")]:
        if base in R and other in R:
            pairs[f"{base}|{other}"] = {t: paired(R[base], R[other], by_t[t]) for t in QTYPES}
    S["paired"] = pairs

    if "orig4" in R:
        deb = debias_loo(R["orig4"], qs)
        S["debiased_orig4"] = {t: list(acc_of(deb, by_t[t])) for t in QTYPES}
        # agreement of the rerun with E1 for temporal/intent (same setting, fixed prompt)
        agree = {t: sum(1 for q in by_t[t] if (t, q.scene) in R["orig4"]
                        and R["orig4"][(t, q.scene)]["pred"] == e1[(t, q.scene)]["pred"]) for t in QTYPES}
        S["rerun_agrees_with_e1"] = agree

    # item categories (VBenchComp-style) from blind / shuffle4 / orig4
    if all(c in R for c in ("orig4", "shuffle4", "blind")):
        cats = {}
        for t in QTYPES:
            cc = Counter()
            for q in by_t[t]:
                key = (t, q.scene)
                if key not in R["orig4"]:
                    continue
                ok = lambda c: key in R[c] and is_ok(R[c][key], q)
                if not ok("orig4"):
                    cc["wrong"] += 1
                elif ok("blind"):
                    cc["blind-answerable"] += 1
                elif ok("shuffle4"):
                    cc["order-free"] += 1
                else:
                    cc["order-dependent"] += 1
            cats[t] = cc
        S["categories"] = {t: dict(v) for t, v in cats.items()}
        categories_fig(figs / "fig_categories.pdf", cats)

    probe_conds = [("orig4", "4 frames, ordered", BLUE), ("shuffle4", "shuffled", ORANGE),
                   ("reverse4", "reversed", AQUA), ("single1", "1 frame", YELLOW), ("blind", "no video", G3)]
    if "orig4" in R:
        grouped_bars(figs / "fig_probes.pdf", [TNAME[t] for t in QTYPES],
                     [(lab, col, [A(c, t) if c in R else None for t in QTYPES]) for c, lab, col in probe_conds],
                     chance_by_group=[blind[t]["chance"] for t in QTYPES], width=3.4, height=2.0)
        curve = {t: [(f, A(c, t)) for f, c in [(1, "single1"), (2, "orig2"), (4, "orig4"), (8, "orig8")] if c in R]
                 for t in QTYPES}
        if sum(len(v) for v in curve.values()) >= 6:
            frames_fig(figs / "fig_frames.pdf", curve)

    # latency / memory
    lat = {}
    for c, rows in R.items():
        v = sorted(r["latency_s"] for r in rows.values() if "latency_s" in r)
        m = [r["peak_mem_gb"] for r in rows.values() if "peak_mem_gb" in r]
        tok = [r["n_tokens"] for r in rows.values() if "n_tokens" in r]
        mass = [r["letter_mass"] for r in rows.values() if "letter_mass" in r]
        if v:
            lat[c] = dict(median_s=v[len(v) // 2], peak_gb=max(m), tokens=sum(tok) / len(tok),
                          letter_mass=sum(mass) / len(mass), gpu=next(iter(rows.values())).get("gpu", ""))
    S["latency"] = lat

    write_tex(gen, S, accs, blind, pairs, R)
    (res / "summary.json").write_text(json.dumps(S, indent=1, default=str))
    print(json.dumps({k: S[k] for k in ("e1_overall", "conds_present", "run_tag")}, indent=1))
    for t in QTYPES:
        b = blind[t]
        print(f"{t:9s} E1 {b['e1']}/60  always-A {b['always_a']}  prior {b['prior']}  qprior {b['qprior']}  "
              f"chance {b['chance']:.2f}  p(E1 vs chance) {fmt_p(b['e1_p_chance'])}  "
              f"McNemar E1 vs best prior b={b['e1_vs_prior_b']} c={b['e1_vs_prior_c']} p={fmt_p(b['e1_vs_prior_p'])}")


def write_tex(gen: Path, S, accs, blind, pairs, R):
    M = []

    def mac(name, val):
        M.append(f"\\newcommand{{\\{name}}}{{{val}}}")

    for t, tn in [("temporal", "Temp"), ("spatial", "Spat"), ("intent", "Int")]:
        b = blind[t]
        mac(f"EOne{tn}", b["e1"])
        mac(f"Prior{tn}", max(b["prior"], b["qprior"]))
        mac(f"AlwaysA{tn}", b["always_a"])
        mac(f"Top{tn}", b["top_answer_n"])
    mac("EOneAll", S["e1_overall"])
    mac("IntPriorShare", f"{100 * blind['intent']['prior_top_share']:.0f}")
    mac("RunsPresent", "yes" if R else "no")
    (gen / "macros.tex").write_text("\n".join(M) + "\n")

    # Table 1: E1 vs blind baselines
    L = ["\\begin{tabular}{lccccc}", "\\toprule",
         "Type & Chance & Always A & Blind prior & \\textbf{VLM (E1)} & $p$ vs.\\ prior \\\\", "\\midrule"]
    for t in QTYPES:
        b = blind[t]
        bp = max(b["prior"], b["qprior"])
        e1 = f"{b['e1']}/60" + ("$^\\dagger$" if b["e1_invalid"] else "")
        L.append(f"{TNAME[t]} & {100 * b['chance']:.0f}\\% & {b['always_a']}/60 & {bp}/60 & {e1} & "
                 f"{fmt_p(b['e1_vs_prior_p']) if not b['e1_invalid'] else '--'} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (gen / "tab_e1.tex").write_text("\n".join(L) + "\n")

    # Table 2: probes
    def cell(c, t):
        k, n = accs.get(c, {}).get(t, (0, 0))
        return f"{pct(k, n)}" if n else "--"

    L = ["\\begin{tabular}{lcccccc}", "\\toprule",
         "Type & Ordered & Shuffled & Reversed & 1 frame & No video & OSS ($\\Delta$, flips, $p$) \\\\", "\\midrule"]
    for t in QTYPES:
        pr = pairs.get("orig4|shuffle4", {}).get(t)
        if pr and pr["n"]:
            ko, no = accs["orig4"][t]
            ks, ns = accs["shuffle4"][t]
            oss = f"{100 * (ko / no - ks / ns):+.0f} pp, {100 * pr['flip']:.0f}\\%, {fmt_p(pr['p'])}"
        else:
            oss = "--"
        L.append(f"{TNAME[t]} & {cell('orig4', t)} & {cell('shuffle4', t)} & {cell('reverse4', t)} & "
                 f"{cell('single1', t)} & {cell('blind', t)} & {oss} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (gen / "tab_probes.tex").write_text("\n".join(L) + "\n")

    # Table 3: ablations
    deb = S.get("debiased_orig4", {})
    L = ["\\begin{tabular}{lccc}", "\\toprule", "Setting & Temporal & Spatial & Intent \\\\", "\\midrule"]
    for c, lab in [("single1", "1 frame (middle)"), ("orig2", "2 frames"), ("orig4", "4 frames (default)"),
                   ("orig8", "8 frames"), ("shuffle8", "8 frames, shuffled"),
                   ("orig4_mask", "4 frames, timestamp strips masked"),
                   ("shuffle4_mask", "4 frames, masked + shuffled"),
                   ("relabel4", "Option IDs re-lettered A/B/C in listed order")]:
        L.append(f"{lab} & " + " & ".join(cell(c, t) for t in QTYPES) + " \\\\")
    L.append("Letter-prior removal (label-free, LOO) & " + " & ".join(
        pct(*deb[t]) if t in deb else "--" for t in QTYPES) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (gen / "tab_ablation.tex").write_text("\n".join(L) + "\n")

    # Table 4: repairs
    L = ["\\begin{tabular}{lcccc}", "\\toprule", "Method & Temporal & Spatial & Intent & OSS (temporal) \\\\", "\\midrule"]
    for c, sh, lab in [("orig4", "shuffle4", "Baseline (direct answer)"), ("r1_orig4", "r1_shuffle4", "R1 timeline-first"),
                       ("r2_orig4", None, "R2 detector evidence")]:
        oss = "--"
        if sh and c in accs and sh in accs:
            ko, no = accs[c]["temporal"]
            ks, ns = accs[sh]["temporal"]
            if no and ns:
                oss = f"{100 * (ko / no - ks / ns):+.0f} pp"
        L.append(f"{lab} & " + " & ".join(cell(c, t) for t in QTYPES) + f" & {oss} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (gen / "tab_repairs.tex").write_text("\n".join(L) + "\n")

    # Table 5: cost
    L = ["\\begin{tabular}{lcccc}", "\\toprule", "Condition & Tokens & Median s/q & Peak GB & Letter mass \\\\", "\\midrule"]
    for c, d in S["latency"].items():
        cname = c.replace("_", r"\_")
        L.append(f"{cname} & {d['tokens']:.0f} & {d['median_s']:.2f} & {d['peak_gb']:.1f} & {d['letter_mass']:.2f} \\\\")
    if not S["latency"]:
        L.append("\\multicolumn{5}{c}{-- (filled in by the E2 run) --} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (gen / "tab_cost.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
