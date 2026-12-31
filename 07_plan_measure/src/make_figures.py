"""גרפים לשקפים, באנגלית ורק מנתונים סינתטיים או מצרפיים.

results/synth_examples.png   - ארבע תוכניות סינתטיות (תוכנית אמיתית לא נכנסת לגרף ציבורי)
results/real_vs_baselines.png - השוואת הפריסות לתוכניות, מול קווי בסיס (מצרפי)
results/power_control.png    - האם המבחן הגאומטרי מסוגל לזהות סידור נכון (סינתטי)
results/v1_vs_v2.png         - סבב בקרה 1: ארבעה דפוסי כשל, לפני ואחרי (סינתטי)
results/realism_gap.png      - סבב בקרה 2: כמה דיו לא מסווג בתוכניות האמיתיות מול הסינתטיות (מצרפי)
results/v2_vs_v3.png         - סבב בקרה 2: רציפות הקירות, לפני ואחרי (סינתטי)
results/v3_vs_v4.png         - סבב בקרה 3: רציפות מול לכלוך בשלוש הגרסאות (סינתטי)
results/loci_test.png        - המבחן המעוגן לפי לוקוס, עם ביקורת חיובית
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_cv import binarize, find_scale_bars, iou, structure_mask  # noqa: E402
from synth_plans import make_plan  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
BLUE, ORANGE, VIOLET = "#257de0", "#f47230", "#6a4ce2"
GRAY, INK, INK2, GRID = "#b4b4b4", "#1f1f1f", "#5f5f5f", "#e7e7e7"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": GRID,
    }
)


def _hex(c):
    return np.array([int(c[i : i + 2], 16) for i in (1, 3, 5)], float)


def synth_examples():
    fig, axs = plt.subplots(1, 4, figsize=(16, 4.6))
    for ax, (seed, style) in zip(axs, [(1000, "outline"), (1001, "gray"), (1002, "solid"), (1003, "double_line")]):
        p = make_plan(seed, style=style)
        g = np.asarray(p.image)
        b = find_scale_bars(binarize(g))[0]
        m = structure_mask(g, b.length_px / p.bar_m, exclude=[(b.x0, b.x1, b.y0, b.y1)]).mask
        gt = p.wall_mask
        rgb = np.stack([g] * 3, -1).astype(float) * 0.35 + 255 * 0.65
        rgb[m & gt] = _hex(BLUE)
        rgb[gt & ~m] = _hex(ORANGE)
        rgb[m & ~gt] = _hex(VIOLET)
        ax.imshow(rgb.astype(np.uint8))
        ax.add_patch(plt.Rectangle((b.x0 - 3, b.y0 - 3), b.x1 - b.x0 + 6, b.y1 - b.y0 + 6, fill=False, ec=INK, lw=1.5))
        ax.set_title(f"{style.replace('_', ' ')}   IoU {iou(m, gt):.2f}", fontsize=12)
        ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, VIOLET)]
    fig.legend(handles, ["wall, found", "wall, missed", "false wall"], loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Synthetic plans: wall mask from classical CV (scale read from the detected bar, boxed)", fontsize=13)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(RES / "synth_examples.png", dpi=150)
    plt.close(fig)


def _bars(ax, labels, vals, colors, title, ylabel, fmt="{:.2f}", ylim=None, notes=None):
    x = np.arange(len(vals))
    ax.bar(x, vals, width=0.6, color=colors, edgecolor="white", linewidth=2, zorder=3)
    for i, v in enumerate(vals):
        ax.text(i, v, fmt.format(v), ha="center", va="bottom", fontsize=11, color=INK, zorder=4)
    ax.set_xticks(x, labels, fontsize=10)
    ax.set_title(title, fontsize=12, loc="left")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    if ylim:
        ax.set_ylim(*ylim)
    if notes:
        ax.text(0, -0.30, notes, transform=ax.transAxes, fontsize=9, color=INK2, va="top")


def real_vs_baselines():
    s = json.loads((RES / "compare_summary.json").read_text(encoding="utf-8"))["summary"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    _bars(
        axs[0],
        ["extracted loci\non own plan", "same loci on\nother reports' plans"],
        [s["loci_precision"][0], s["loci_precision_other_reports"][0]],
        [BLUE, GRAY],
        "Loci: are extracted loci drawn on the plan?",
        "share found",
        ylim=(0, 1),
        notes=f"n = {s['loci_precision'][1]} reports (baseline n = {s['loci_precision_other_reports'][1]}); plan loci read by a local VLM",
    )
    _bars(
        axs[1],
        ["extracted\nlayout", "same elements,\nshuffled", "layout vs\nother plan"],
        [s["precision"][0], s["shuffle_mean"][0], s["mismatch_mean"][0]],
        [BLUE, GRAY, GRAY],
        "Geometry: built area landing on plan walls",
        "precision (best shift)",
        ylim=(0, 1),
        notes=f"n = {s['precision'][1]} plans with >= 10 px/m; no gain over chance",
    )
    _bars(
        axs[2],
        ["extracted\nwall width", "median of\nother plans"],
        [s["th_err"][0], s["th_err_baseline"][0]],
        [BLUE, GRAY],
        "Wall thickness: error vs plan",
        "mean abs error (m)",
        ylim=(0, 0.25),
        notes="plan thickness measured by distance transform",
    )
    fig.suptitle(
        f"Text-extracted layouts vs the published plans ({s['n_reports']} reports with a valid local extraction and a plan; aggregates only)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(RES / "real_vs_baselines.png", dpi=150)
    plt.close(fig)


def power_control():
    c = json.loads((RES / "control_synth.json").read_text(encoding="utf-8"))
    s = json.loads((RES / "compare_summary.json").read_text(encoding="utf-8"))["summary"]
    rows = [
        ("all elements\ncorrect", c["all"]),
        ("6 correct", c["k6"]),
        ("3 correct", c["k3"]),
        ("3, moved\n~1 m", c["k3_jit1"]),
        ("3, moved\n~3 m", c["k3_jit3"]),
        ("3 from\nother plan", c["mismatch"]),
    ]
    labels = [r[0] for r in rows] + [f"real extraction\n(median {s['n_built_median']:.0f})"]
    vals = [r[1]["beats_95pct"] for r in rows] + [s["beats_95pct_of_shuffles"] / s["precision"][1]]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    _bars(
        ax,
        labels,
        vals,
        [BLUE] * len(rows) + [ORANGE],
        "How often does a layout beat 95% of random shuffles?",
        "share of plans",
        ylim=(0, 1.05),
        fmt="{:.0%}",
        notes=f"Synthetic plans (blue, n = {c['n_plans']}) with known truth, same pipeline as the real plans. "
        f"\nWith few elements the test has little power: even a correct 3-element layout wins only {c['k3']['beats_95pct']:.0%} of the time.",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(RES / "power_control.png", dpi=150)
    plt.close(fig)


def v1_vs_v2():
    """לפני ואחרי התיקונים שנבעו מהבקרה האנושית, על תוכניות סינתטיות עם דפוסי הכשל."""
    f1, f2 = RES / "eval_synth_realism_v1.json", RES / "eval_synth_realism_v2.json"
    if not (f1.exists() and f2.exists()):
        return
    e1, e2 = json.loads(f1.read_text(encoding="utf-8")), json.loads(f2.read_text(encoding="utf-8"))
    styles = [k for k in e1 if k != "all"] + ["all"]
    names = {
        "outline": "stones,\noutline",
        "gray": "stones,\ngray",
        "solid": "solid\nfill",
        "double_line": "two lines,\nopen ends",
        "light_gray": "light gray\nfill *",
        "loose_stones": "loose\nstones *",
        "all": "all",
    }
    x = np.arange(len(styles))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for off, e, c, lab in [(-0.2, e1, GRAY, "before (v1)"), (0.2, e2, BLUE, "after (v2)")]:
        v = [e[k]["iou_true_scale_mean"] for k in styles]
        ax.bar(x + off, v, width=0.38, color=c, edgecolor="white", linewidth=2, zorder=3, label=lab)
        for i, val in enumerate(v):
            ax.text(i + off, val, f"{val:.2f}", ha="center", va="bottom", fontsize=9, color=INK, zorder=4)
    ax.set_xticks(x, [names.get(k, k) for k in styles], fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("wall IoU")
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_title(
        "Human QA found 4 failure modes; each was reproduced in synthetic plans and fixed", fontsize=12, loc="left"
    )
    ax.text(
        0,
        -0.22,
        f"n = {e2['all']['n']} synthetic plans with mosaics, open double lines and locus labels. "
        "* styles added after the human QA.",
        transform=ax.transAxes,
        fontsize=9,
        color=INK2,
        va="top",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(RES / "v1_vs_v2.png", dpi=150)
    plt.close(fig)


NAMES3 = {
    "outline": "stones,\noutline",
    "gray": "stones,\ngray",
    "solid": "solid\nfill",
    "double_line": "two lines,\nopen ends",
    "light_gray": "light gray\nfill",
    "loose_stones": "loose\nstones",
    "open_stones": "open stone\noutlines *",
    "two_face": "two faces,\nempty core *",
    "all": "all",
}


def realism_gap():
    """סבב בקרה 2: "אין התאמה בין רציפות האבנים להגדרת קיר". המדידה שהסבירה את זה, בלי לפתוח תוכנית."""
    f = RES / "ink_gap.json"
    if not f.exists():
        return
    d = json.loads(f.read_text(encoding="utf-8"))
    st = d["synth_level2_by_style"]
    labels = [
        "real plans\n(median)",
        "synthetic,\nround-1 set",
        "synthetic,\nround-2 set",
        "open stone\noutlines *",
        "two faces,\nempty core *",
    ]
    vals = [
        d["real_median"]["unkept_share"],
        d["synth_level1_median"]["unkept_share"],
        d["synth_level2_median"]["unkept_share"],
        st["open_stones"]["unkept_share"],
        st["two_face"]["unkept_share"],
    ]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    _bars(
        ax,
        labels,
        vals,
        [ORANGE, GRAY, GRAY, BLUE, BLUE],
        "Ink the wall detector leaves unclassified: real plans vs synthetic",
        "share of ink",
        fmt="{:.0%}",
        ylim=(0, 0.65),
        notes=f"Real: median over {d['real_median']['n']} plans with >= 10 px/m, aggregate only. Most of it is open strokes "
        f"of stone size (median {d['real_median']['open_diag_med_m']:.2f} m).\n* drawing styles added to the synthetic "
        "generator after the second human QA round, so the fix can be measured on known truth.",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(RES / "realism_gap.png", dpi=150)
    plt.close(fig)


def v2_vs_v3():
    """סבב בקרה 2, לפני ואחרי: IoU לפי סגנון על הסט עם דפוסי הכשל, ושיעור הקירות הרציפים בכל הסטים."""
    f2, f3 = RES / "eval_synth_realism2_v2.json", RES / "eval_synth_realism2_v3.json"
    if not (f2.exists() and f3.exists()):
        return
    e2, e3 = json.loads(f2.read_text(encoding="utf-8")), json.loads(f3.read_text(encoding="utf-8"))
    styles = [k for k in e3 if k != "all"] + ["all"]
    fig, axs = plt.subplots(1, 2, figsize=(16, 5), gridspec_kw={"width_ratios": [2.3, 1]})
    ax = axs[0]
    x = np.arange(len(styles))
    for off, e, c, lab in [(-0.2, e2, GRAY, "before (v2)"), (0.2, e3, BLUE, "after (v3)")]:
        v = [e[k]["iou_true_scale_mean"] for k in styles]
        ax.bar(x + off, v, width=0.38, color=c, edgecolor="white", linewidth=2, zorder=3, label=lab)
        for i, val in enumerate(v):
            ax.text(i + off, val, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, color=INK, zorder=4)
    ax.set_xticks(x, [NAMES3.get(k, k) for k in styles], fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("wall IoU")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.set_title("Round-2 failure mode: stones not joined into walls", fontsize=12, loc="left")
    ax.text(
        0,
        -0.2,
        f"n = {e3['all']['n']} synthetic plans (round-2 set: rotated drawings, bedrock hachures, 80% of text read). "
        "* styles added after the second QA round.",
        transform=ax.transAxes,
        fontsize=9,
        color=INK2,
        va="top",
    )
    ax = axs[1]
    sets = [
        ("basic", "eval_synth"),
        ("round-1 set,\n80% text read", "eval_synth_realism_read08"),
        ("round-2 set", "eval_synth_realism2"),
        ("round-2 set,\nnew seeds", "eval_synth_realism2_holdout"),
    ]
    sets = [(lab, stem) for lab, stem in sets if (RES / f"{stem}_v3.json").exists() or stem == "eval_synth"]
    x = np.arange(len(sets))
    for off, ver, c, lab in [(-0.2, "v2", GRAY, "before (v2)"), (0.2, "v3", BLUE, "after (v3)")]:
        v = []
        for _, stem in sets:
            fn = RES / f"{stem}_{ver}.json"
            v.append(json.loads(fn.read_text(encoding="utf-8"))["all"]["walls_continuous_share_mean"])
        ax.bar(x + off, v, width=0.38, color=c, edgecolor="white", linewidth=2, zorder=3, label=lab)
        for i, val in enumerate(v):
            ax.text(i + off, val, f"{val:.0%}", ha="center", va="bottom", fontsize=8.5, color=INK, zorder=4)
    ax.set_xticks(x, [s[0] for s in sets], fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share of walls found as one piece")
    ax.set_title("Continuous walls", fontsize=12, loc="left")
    ax.text(
        0,
        -0.2,
        "A wall counts if >= 60% of it is marked, in one piece.",
        transform=ax.transAxes,
        fontsize=9,
        color=INK2,
        va="top",
    )
    for ax in axs:
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(RES / "v2_vs_v3.png", dpi=150)
    plt.close(fig)


def v3_vs_v4():
    """סבב בקרה 3: גרסה 4 כפשרה. רציפות מול לכלוך, בשלושת הסטים של סבב 2 (השלישי לא שימש לבחירה)."""
    sets = [
        ("round-2 set", "eval_synth_realism2"),
        ("new seeds", "eval_synth_realism2_holdout"),
        ("third set\n(not used to tune)", "eval_synth_realism2_fresh"),
    ]
    if not all((RES / f"{s}_v{v}.json").exists() for _, s in sets for v in (2, 3, 4)):
        return
    E = {
        (s, v): json.loads((RES / f"{s}_v{v}.json").read_text(encoding="utf-8"))["all"]
        for _, s in sets
        for v in (2, 3, 4)
    }
    fig, axs = plt.subplots(1, 2, figsize=(14, 5))
    panels = [
        ("walls_continuous_share_mean", "share of walls found as one piece", "Continuity: higher is better", "{:.0%}"),
        ("stray_m2_median", "mask far from walls (m², median)", "Clutter: lower is better", "{:.2f}"),
    ]
    x = np.arange(len(sets))
    for ax, (key, ylab, title, fmt) in zip(axs, panels):
        for off, v, c, lab in [(-0.27, 2, GRAY, "v2"), (0.0, 3, BLUE, "v3"), (0.27, 4, ORANGE, "v4")]:
            vals = [E[(s, v)][key] for _, s in sets]
            ax.bar(x + off, vals, width=0.26, color=c, edgecolor="white", linewidth=2, zorder=3, label=lab)
            for i, val in enumerate(vals):
                ax.text(i + off, val, fmt.format(val), ha="center", va="bottom", fontsize=8.5, color=INK, zorder=4)
        ax.set_xticks(x, [s[0] for s in sets], fontsize=9.5)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=12, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axs[0].set_ylim(0, 1.05)
    axs[0].legend(frameon=False, loc="upper left", ncol=3)
    fig.text(
        0.01,
        0.02,
        "64 synthetic plans per set. v3 joined more stones into walls; human QA round 3 then found more red off the walls.\n"
        "v4: an open stone is built from one ink part only, and core bridging reaches 0.6 m instead of 0.8 m.",
        fontsize=9,
        color=INK2,
        va="bottom",
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(RES / "v3_vs_v4.png", dpi=150)
    plt.close(fig)


def loci_test():
    fc, fr = RES / "control_loci.json", RES / "loci_summary.json"
    if not (fc.exists() and fr.exists()):
        return
    c = json.loads(fc.read_text(encoding="utf-8"))
    r = json.loads(fr.read_text(encoding="utf-8"))["summary"]
    rows = [
        ("all loci,\ncorrect", c["correct"]),
        ("4 loci,\ncorrect", c["correct_4"]),
        ("4 loci,\nmoved ~1 m", c["jitter_1m_4"]),
        ("4 loci,\nmoved ~3 m", c["jitter_3m_4"]),
        ("4 loci,\nrandom", c["random_4"]),
    ]
    n_real = max(1, r["n_with_arrangement_test"])
    labels = [k for k, _ in rows] + [
        f"real extraction\n({r['n_p_below_0.05']} of {r['n_with_arrangement_test']} reports)"
    ]
    vals = [v["share_p_below_0.05"] for _, v in rows] + [r["n_p_below_0.05"] / n_real]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    _bars(
        ax,
        labels,
        vals,
        [BLUE] * len(rows) + [ORANGE],
        "Locus-anchored test: is the extracted arrangement better than shuffled correspondences?",
        "share with p < 0.05",
        ylim=(0, 1.05),
        fmt="{:.0%}",
        notes=f"Each extracted element is matched to its locus label on the plan (labels found by CV, read by a local VLM).\n"
        f"Rigid fit in metres; baseline = the same fit after shuffling which label belongs to which element. "
        f"Synthetic: n = {c['n_plans']} plans with known truth.\nReal: only reports with 4-5 matched loci; "
        f"combined p = {r['fisher_combined_p']:.2f} (Fisher), driven mainly by one report. "
        f"Preliminary: {r['n_with_arrangement_test']} reports.",
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(RES / "loci_test.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    synth_examples()
    real_vs_baselines()
    power_control()
    v1_vs_v2()
    realism_gap()
    v2_vs_v3()
    v3_vs_v4()
    loci_test()
    print("נשמר:", ", ".join(p.name for p in sorted(RES.glob("*.png"))))
