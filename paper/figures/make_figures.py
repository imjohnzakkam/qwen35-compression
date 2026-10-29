#!/usr/bin/env python3
"""Draw every figure in the paper from paper/data/results.json, as vector PDFs.

    uv run --no-project --with matplotlib --with numpy python paper/figures/make_figures.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE.parent / "data" / "results.json").read_text(encoding="utf-8"))

RUST, RUST_LIGHT, NAVY, SLATE, GREY, INK = "#B4461A", "#E7B49A", "#23395B", "#6E7B91", "#A7AFBC", "#1F2430"
COL, WIDE = 3.25, 6.75  # inches: one column, both columns

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)


PREVIEW = None  # a folder for PNG previews, set by --preview


def save(fig, name: str) -> None:
    fig.savefig(HERE / f"{name}.pdf")
    if PREVIEW:
        fig.savefig(Path(PREVIEW) / f"{name}.png", dpi=150)
    plt.close(fig)
    print("wrote", name)


def fig_bytes() -> None:
    fig, (a, b) = plt.subplots(2, 1, figsize=(COL, 2.5), gridspec_kw={"height_ratios": [1, 2.2], "hspace": 1.05})
    parts = DATA["composition_4b_gb"]
    colors = [NAVY, GREY, RUST]
    short = ["4-bit body", "vision", "BF16 vocabulary"]
    left = 0.0
    for (name, gb), color, label in zip(parts.items(), colors, short):
        a.barh(0, gb, left=left, color=color, height=0.6)
        a.text(left + gb / 2, 0, f"{label}\n{gb:.2f} GB", ha="center", va="center", fontsize=6, color="white")
        left += gb
    a.set_xlim(0, left)
    a.set_yticks([])
    a.set_xlabel("GB in a 3.78 GB W4A16 export of Qwen3.5-4B")
    a.set_title("(a) Where the bytes go", loc="left")
    a.spines["left"].set_visible(False)
    names = list(DATA["vocab_share"])
    shares = [100 * DATA["vocab_share"][n]["share"] for n in names]
    tied = [DATA["vocab_share"][n]["tied"] for n in names]
    y = np.arange(len(names))[::-1]
    b.barh(y, shares, color=[RUST if t else RUST_LIGHT for t in tied], height=0.65)
    for yi, s, t in zip(y, shares, tied):
        b.text(s + 1, yi, f"{s:.0f}%" + ("" if t else "  (untied: two tables)"), va="center", fontsize=6.5)
    b.set_yticks(y, [n.replace("Qwen3.5-", "") for n in names])
    b.set_xlim(0, 80)
    b.set_xlabel("Vocabulary share of a standard W4A16 export (%)")
    b.set_title("(b) Across the Qwen3.5 family", loc="left")
    save(fig, "fig_bytes")


def fig_coverage() -> None:
    c = DATA["coverage"]
    k = np.array(c["rows_k"])
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    ax.plot(k, c["census_on_bf16_answers"], "-o", color=RUST, ms=3, lw=1.4, label="census ranking, BF16 answers")
    ax.plot(k, c["chat_wiki_on_bf16_answers"], "--o", color=GREY, ms=2.5, lw=1, label="chat + Wikipedia ranking")
    ax.plot(k, c["token_id_order_on_bf16_answers"], ":o", color=SLATE, ms=2.5, lw=1, label="token-ID order")
    ax.plot(k, c["census_on_non_english"], "-s", color=NAVY, ms=3, lw=1.4, label="census ranking, non-English text")
    ax.scatter([64], [c["multilingual_census_at_64k"]["non_english"]], marker="*", s=40, color=NAVY, zorder=5)
    ax.annotate("multilingual census", (64, 93.2), (14, 52), fontsize=6.5, color=NAVY,
                arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 0.6})
    ax.set_xscale("log", base=2)
    ax.set_xticks(k, [f"{x}k" for x in k])
    ax.set_ylim(0, 102)
    ax.set_xlabel("busiest rows kept (log scale)")
    ax.set_ylabel("held-out tokens covered (%)")
    ax.axvline(64, color=INK, lw=0.5, ls=":")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.40), frameon=False, fontsize=6)
    save(fig, "fig_coverage")


def fig_bits() -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDE, 2.0), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.35})
    bits = np.linspace(4, 8, 50)
    a.plot(bits, 0.0417 * 4.0 ** -(bits - 4.12), "--", color=INK, lw=0.8, label=r"$0.042 \times 4^{-(b-4.12)}$")
    pts = [("GPTQ", 4.12, 0.054, GREY), ("AWQ", 4.12, 0.050, GREY), ("AutoRound", 4.12, 0.0417, SLATE),
           ("Glaze v2", 4.83, 0.0143, NAVY), ("Blaze-Q", 6.8, 0.0018, RUST)]
    for name, b_, l_, col in pts:
        a.scatter(b_, l_, color=col, s=22, zorder=4)
    a.annotate("GPTQ, AWQ, AutoRound", (4.12, 0.05), (4.4, 0.075), fontsize=6.5)
    a.annotate("Glaze v2 (4.83 b)", (4.83, 0.0143), (5.05, 0.02), fontsize=6.5, color=NAVY)
    a.annotate("Blaze-Q (≈6.8 b)", (6.8, 0.0018), (6.85, 0.0045), fontsize=6.5, color=RUST)
    a.scatter(8.0, 0.011, facecolor="none", edgecolor=INK, s=22)
    a.annotate("INT8 W8A8\n(activations too)", (8.0, 0.011), (6.95, 0.02), fontsize=6.5)
    a.set_yscale("log")
    a.set_ylim(1e-4, 0.15)
    a.set_xlabel("bits per body weight")
    a.set_ylabel("excess loss (nats/token)")
    a.set_title("(a) Drift falls about 4× per added bit", loc="left")
    a.legend(loc="lower left", frameon=False)
    lev = DATA["levers_bits"]
    names = ["rounding ceiling", "vector-code ceiling", "8-bit vision tower", "vocabulary ladder"]
    labels = ["better rounding\n(WaterSIC bound)", "vector codes\n(WaterSIC bound)", "8-bit vision tower", "vocabulary ladder"]
    vals = [lev[n] for n in names]
    y = np.arange(4)[::-1]
    for yi, v, n in zip(y, vals, names):
        if "ceiling" in n:
            b.barh(yi, v, height=0.6, fill=False, hatch="////", edgecolor=INK, lw=0.6)
        else:
            b.barh(yi, v, height=0.6, color=RUST if "ladder" in n else NAVY)
        b.text(v + 0.04, yi, f"{v:.2f}", va="center", fontsize=6.5)
    b.set_yticks(y, labels, fontsize=6.5)
    b.set_xlim(0, 2.3)
    b.set_xlabel("bits per body weight added, Qwen3.5-4B at 3.78 GB")
    b.set_title("(b) What each lever can buy", loc="left")
    save(fig, "fig_bits")


def fig_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(WIDE, 1.25))
    ax.set_xlim(-0.5, 102.5)
    ax.set_ylim(0, 20)
    ax.axis("off")
    steps = [
        ("1  Census", "count token use on\nbroad text, once per\ntokenizer (CPU)"),
        ("2  Ladder", "busiest 65,536 rows\nat 8 bits, the rest\nat 4 bits"),
        ("3  Body menu", "each fused unit\ntakes 4, 6 or 8 bits,\ngroup 128"),
        ("4  Byte market", "price units by KL;\nknapsack at a\nfixed file size"),
        ("5  Serve", "compressed-tensors\nbody, tiered table,\nvLLM plugin"),
    ]
    w, gap = 17.6, 2.9
    for i, (title, body) in enumerate(steps):
        x = 1 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, 2), w, 16, boxstyle="round,pad=0.4,rounding_size=1.5",
                                    fc="#FBF8F2", ec=RUST if i == 3 else NAVY, lw=0.9))
        ax.text(x + w / 2, 15, title, ha="center", va="center", fontsize=7, weight="bold")
        ax.text(x + w / 2, 7.8, body, ha="center", va="center", fontsize=5.9, color="#3E4553", linespacing=1.25)
        if i < len(steps) - 1:
            ax.add_patch(FancyArrowPatch((x + w + 0.6, 10), (x + w + gap - 0.6, 10), arrowstyle="-|>",
                                         mutation_scale=7, color=RUST, lw=0.9))
    save(fig, "fig_pipeline")


def fig_drift() -> None:
    rows = [r for r in DATA["drift_4b"] if r["kind"] in ("baseline", "reference", "blaze", "ablation")]
    rows = [r for r in rows if r["name"] != "Blaze-Q, English ladder"]
    rows.sort(key=lambda r: -r["excess"])
    colors = {"baseline": GREY, "reference": NAVY, "blaze": RUST, "ablation": RUST_LIGHT}
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r["excess"] for r in rows], color=[colors[r["kind"]] for r in rows], height=0.65)
    for yi, r in zip(y, rows):
        ax.text(r["excess"] * 1.12, yi, (f"{r['excess']:.3f}" if r["excess"] >= 0.01 else f"{r['excess']:.4f}") + f"  ({100 * r['flips']:.2f}%)", va="center", fontsize=6)
    ax.set_yticks(y, [r["name"] + (f", {r['bytes'] / 1e9:.2f} GB" if r["bytes"] > 4e9 or r["name"] == "Blaze-S" else "") for r in rows], fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 0.4)
    ax.set_xlabel("excess loss over BF16 (nats/token, log); flip rate in brackets")
    save(fig, "fig_drift")


def fig_radar() -> None:
    s = DATA["suite_4b"]
    tasks = s["tasks"]
    n = len(tasks)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    fig = plt.figure(figsize=(COL, 3.25))
    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    lo, hi = 0.86, 1.02

    def ratios(name):
        out = []
        for t, v, b in zip(tasks, s[name], s["BF16"]):
            out.append(b / v if "ppl" in t else v / b)
        return out

    series = [("GPTQ", GREY, 1.0, "-"), ("AutoRound", SLATE, 1.0, "-"), ("Glaze v2", NAVY, 1.1, "-"), ("Blaze-Q", RUST, 1.7, "-")]
    for name, col, lw, ls in series:
        r = ratios(name)
        ax.plot(ang + ang[:1], r + r[:1], color=col, lw=lw, ls=ls, label=name)
    ax.fill(ang + ang[:1], ratios("Blaze-Q") + ratios("Blaze-Q")[:1], color=RUST, alpha=0.10)
    ax.plot(ang + ang[:1], [1] * (n + 1), color=INK, lw=0.8, ls="--", label="BF16")
    ax.set_ylim(lo, hi)
    ax.set_yticks([0.9, 0.95, 1.0], ["90%", "95%", ""], fontsize=5.5)
    ax.set_xticks(ang, [t.replace(" ppl", "\n(1/ppl)") for t in tasks], fontsize=6)
    ax.tick_params(axis="x", pad=1)
    ax.grid(lw=0.4, color="#D6D1C4")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5, frameon=False, fontsize=6, handlelength=1.4, columnspacing=0.9)
    save(fig, "fig_radar")


def fig_frontier() -> None:
    by = {r["name"]: r for r in DATA["drift_4b"]}
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    pairs = [("GPTQ W4A16", "GPTQ + ladder"), ("AutoRound W4A16", "AutoRound + ladder"), ("Glaze v2 (in-domain)", "Glaze v2 + ladder")]
    for src, dst in pairs:
        a, b = by[src], by[dst]
        ax.annotate("", (b["bytes"] / 1e9 + 0.03, b["excess"]), (a["bytes"] / 1e9 - 0.03, a["excess"]),
                    arrowprops={"arrowstyle": "-|>", "color": "#8A8F99", "lw": 0.7})
    pts = [
        ("GPTQ W4A16", GREY, "GPTQ", (4, 2)), ("AutoRound W4A16", SLATE, "AutoRound", (4, -7)),
        ("Glaze v2 (in-domain)", NAVY, "Glaze v2", (4, -3)), ("Blaze-Q, 4/8-bit kernels", RUST_LIGHT, "Blaze-Q 4/8", (4, 1)),
        ("GPTQ + ladder", GREY, "", (0, 0)), ("AutoRound + ladder", SLATE, "", (0, 0)), ("Glaze v2 + ladder", NAVY, "", (0, 0)),
        ("Blaze-S", RUST, "Blaze-S", (-6, -9)), ("Blaze-Q", RUST, "Blaze-Q", (5, -2)),
        ("INT8 W8A8", INK, "INT8 W8A8", (-38, 4)),
    ]
    for name, col, label, off in pts:
        r = by[name]
        ax.scatter(r["bytes"] / 1e9, r["excess"], color=col, s=26 if "Blaze" in name else 16, zorder=4,
                   marker="o" if name != "INT8 W8A8" else "D")
        if label:
            ax.annotate(label, (r["bytes"] / 1e9, r["excess"]), xytext=off, textcoords="offset points", fontsize=6.3,
                        color=RUST if "Blaze" in label else INK)
    ax.text(3.33, 0.075, "ladder: −0.86 GB,\nsame drift", fontsize=6, color="#5A6170", ha="center")
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 0.12)
    ax.set_xlim(2.45, 5.75)
    ax.set_xlabel("file size (GB)")
    ax.set_ylabel("excess loss (nats/token, log)")
    save(fig, "fig_frontier")


def fig_units() -> None:
    units = DATA["units"]
    fig, ax = plt.subplots(figsize=(WIDE, 1.9))
    x = np.arange(32)
    for part, off, base_col in (("mixer", -0.2, NAVY), ("ffn", 0.2, GREY)):
        sel = [u for u in units if u["part"] == part]
        vals = [u["price_w4"] for u in sel]
        cols = [RUST if u["eight_bit_in_blaze_q"] else base_col for u in sel]
        ax.bar(x + off, vals, width=0.38, color=cols, edgecolor="none")
    ax.set_yscale("log")
    ax.set_xticks(x, [str(i) for i in x], fontsize=6)
    ax.set_xlabel("layer (token mixer left bar, FFN right bar)")
    ax.set_ylabel("KL added alone at 4 bits")
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=NAVY, label="token mixer, 6-bit in Blaze-Q"), Patch(color=GREY, label="FFN, 6-bit in Blaze-Q"),
                       Patch(color=RUST, label="raised to 8 bits by the market (23 of 64)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, ncol=3, fontsize=6.3)
    ax.set_xlim(-0.7, 31.7)
    save(fig, "fig_units")


def fig_tasks() -> None:
    t = DATA["tasks"]
    groups = [("mgsm_non_english", "MGSM, 10 other languages"), ("humaneval", "HumanEval"), ("mbpp", "MBPP")]
    models = [("gptq_w4a16_g128", "GPTQ W4A16", GREY), ("blaze_q6_ml", "Blaze-Q", RUST), ("blaze_s2", "Blaze-S", NAVY)]
    fig, ax = plt.subplots(figsize=(COL, 2.5))
    yticks, ylabels, y = [], [], 0
    for key, title in groups:
        base = t["bf16"]["summary"][key]["accuracy"]
        ax.text(-12.5, y + 0.75, f"{title} (BF16 {base:.1f})", fontsize=6.5, weight="bold", va="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6}, zorder=5)
        for m, label, col in models:
            y -= 1
            d = t[m]["vs_bf16"][key]
            ax.plot([d["low"], d["high"]], [y, y], color=col, lw=1.6)
            ax.scatter(d["delta"], y, color=col, s=18, zorder=4)
            ax.text(21.5, y, f"{d['delta']:+.1f} [{d['low']:+.1f}, {d['high']:+.1f}]", fontsize=5.8, va="center", ha="right")
            yticks.append(y)
            ylabels.append(label)
        y -= 1.7
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(yticks, ylabels, fontsize=6.5)
    ax.set_xlim(-12.5, 21.5)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.spines["bottom"].set_bounds(-12, 12)
    ax.set_ylim(y + 0.6, 1.2)
    ax.set_xlabel("accuracy change from BF16 (points), paired 95% interval")
    save(fig, "fig_tasks")


def fig_multilingual() -> None:
    d = DATA["domains"]
    langs = ["ml_th", "ml_ja", "ml_zh", "ml_ru", "ml_sw", "ml_fr", "ml_es", "ml_de", "ml", "code"]
    names = ["Thai", "Japanese", "Chinese", "Russian", "Swahili", "French", "Spanish", "German", "all 11", "code"]
    series = [("GPTQ W4A16", GREY), ("Blaze-Q, English ladder", RUST_LIGHT), ("Blaze-Q", RUST)]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    x = np.arange(len(langs))
    for i, (name, col) in enumerate(series):
        vals = [max(d[name][g], 1e-4) for g in langs]
        ax.bar(x + (i - 1) * 0.27, vals, width=0.26, color=col, label=name.replace("Blaze-Q", "Blaze-Q, multilingual") if name == "Blaze-Q" else name)
    ax.set_yscale("log")
    ax.set_ylim(3e-4, 0.3)
    ax.set_xticks(x, names, rotation=45, ha="right", fontsize=6.3)
    ax.set_ylabel("excess loss on BF16's answers (log)")
    ax.legend(frameon=False, fontsize=6, loc="upper right", ncol=1)
    save(fig, "fig_multilingual")


def fig_serving() -> None:
    long = DATA["long_context"]
    order = [("bf16", "BF16"), ("gptq_w4a16_g128", "GPTQ W4A16"), ("blaze_q6_ml", "Blaze-Q"), ("blaze_s2", "Blaze-S")]
    serving = DATA["serving_4b"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.7), gridspec_kw={"wspace": 0.75})
    y = np.arange(4)[::-1]
    kv = [long[k]["kv_cache_gib"] for k, _ in order]
    cols = [GREY, GREY, RUST_LIGHT, RUST]
    a.barh(y, kv, color=cols, height=0.6)
    for yi, v, k in zip(y, kv, order):
        a.text(v + 0.3, yi, f"{v:.1f}", va="center", fontsize=6)
    a.set_yticks(y, [n for _, n in order], fontsize=6.3)
    a.set_xlim(0, 19)
    a.set_xlabel("KV cache (GiB)")
    a.set_title("(a) at 0.85 of an A30", loc="left", fontsize=7)
    speed = [serving[n]["single"] for _, n in order]
    b.barh(y, speed, color=cols, height=0.6)
    for yi, v in zip(y, speed):
        b.text(v + 4, yi, f"{v}", va="center", fontsize=6)
    b.set_yticks(y, ["" for _ in order])
    b.set_xlim(0, 215)
    b.set_xlabel("tokens/s, one stream")
    b.set_title("(b) decode speed", loc="left", fontsize=7)
    save(fig, "fig_serving")


def fig_teaser() -> None:
    """Same bytes, different split: where three 4B checkpoints spend their file, and what it buys."""
    rows = [
        # name, (body, vision, vocabulary) GB, excess loss, label colour
        ("GPTQ W4A16", (1.84, 0.67, 1.27), 0.054, GREY),
        ("AutoRound W4A16", (1.84, 0.67, 1.27), 0.042, SLATE),
        ("Blaze-Q", (3.02, 0.35, 0.41), 0.0018, RUST),
        ("Blaze-S", (1.84, 0.35, 0.41), 0.042, RUST),
    ]
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.75), gridspec_kw={"width_ratios": [2.15, 1], "wspace": 0.08})
    y = np.arange(len(rows))[::-1]
    shades = {"body": NAVY, "vision": GREY, "vocab": RUST}
    for yi, (name, (body, vision, vocab), _, _) in zip(y, rows):
        a.barh(yi, body, color=shades["body"], height=0.62)
        a.barh(yi, vision, left=body, color=shades["vision"], height=0.62)
        a.barh(yi, vocab, left=body + vision, color=shades["vocab"], height=0.62)
        total = body + vision + vocab
        a.text(total + 0.05, yi, f"{total:.2f} GB", va="center", fontsize=6.2)
    a.text(0.92, y[0] + 0.48, "4-bit body", ha="center", va="bottom", fontsize=5.8, color=NAVY)
    a.text(2.17, y[0] + 0.48, "vision", ha="center", va="bottom", fontsize=5.8, color="#5A6170")
    a.text(3.15, y[0] + 0.48, "BF16 vocab", ha="center", va="bottom", fontsize=5.8, color=RUST)
    a.text(1.51, y[2], "6/8-bit body", ha="center", va="center", fontsize=5.8, color="white")
    a.set_yticks(y, [r[0] for r in rows], fontsize=6.5)
    for tick, row in zip(a.get_yticklabels(), rows):
        if row[0].startswith("Blaze"):
            tick.set_color(RUST)
            tick.set_fontweight("bold")
    a.set_xlim(0, 4.55)
    a.set_ylim(-0.55, len(rows) - 0.1)
    a.set_xlabel("file size (GB)")
    a.set_title("(a) where the bytes go", loc="left", fontsize=7)
    b.barh(y, [r[2] for r in rows], color=[r[3] for r in rows], height=0.62)
    for yi, row in zip(y, rows):
        b.text(row[2] * 1.25, yi, f"{row[2]:.3f}" if row[2] >= 0.01 else f"{row[2]:.4f}", va="center", fontsize=6.2,
               color=RUST if row[0] == "Blaze-Q" else INK, weight="bold" if row[0] == "Blaze-Q" else "normal")
    b.set_xscale("log")
    b.set_xlim(8e-4, 0.6)
    b.set_ylim(-0.55, len(rows) - 0.1)
    b.set_yticks([])
    b.spines["left"].set_visible(False)
    b.set_xlabel("drift (log)")
    b.set_title("(b) excess loss", loc="left", fontsize=7)
    save(fig, "fig_teaser")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 2 and sys.argv[1] == "--preview":
        PREVIEW = sys.argv[2]
    for draw in (fig_teaser, fig_bytes, fig_coverage, fig_bits, fig_pipeline, fig_drift, fig_radar, fig_frontier, fig_units,
                 fig_tasks, fig_multilingual, fig_serving):
        draw()
