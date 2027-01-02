"""Build the Qwen4-35B-A3B Nagi-E27 HF model card locally (identical design system to Glimmer docs/model-card)."""

import csv
import html
import re
import shutil
import zipfile
from math import cos, pi, sin
from pathlib import Path

import markdown
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parent
o = root / "build"
for folder in ("assets", "svg"):
    (o / folder).mkdir(parents=True, exist_ok=True)

groups: dict[str, list[tuple]] = {}
with (root / "metrics_qwen4.csv").open(encoding="utf-8", newline="") as f:
    reader = csv.reader(f)
    next(reader)
    for suite, metric, nagi, unsloth, diff, unit in reader:
        groups.setdefault(suite, []).append((metric, nagi, unsloth, float(diff), unit))

pw = sync_playwright().start()
b = pw.chromium.launch(
    channel="chrome"
    if shutil.which("google-chrome") or Path("/Applications/Google Chrome.app").exists()
    else "chromium"
)
p = b.new_page(device_scale_factor=1)

fg = "#101f39"
blue = "#1647aa"
red = "#b03c22"
mut = "#4d5a6c"
line = "#c8cbd0"
bg = "#faf8f1"
slate = "#69758a"
ochre = "#94611e"
teal = "#2b6f6a"


def t(x, y, v, size=18, c="#091621", w=500, align="start", space=0, font="Helvetica Neue"):
    return (
        f'<text x="{x}" y="{y}" font-family="{font},Arial" font-size="{size}" '
        f'font-weight="{w}" fill="{c}" letter-spacing="{space}" text-anchor="{align}">'
        f"{html.escape(str(v))}</text>"
    )


def r(x, y, w, h, c, rad=0):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{rad}"/>'


def ser(x, y, v, size, c=fg, align="start", w=400):
    return t(x, y, v, size, c, w, align, -0.035 * size, "Baskerville")


def label(x, y, v, c=fg, align="start"):
    return t(x, y, v, 14, c, 600, align, 1.65)


def val(x):
    return float(str(x).rstrip("%").replace(",", ""))


def fmt1(d, rel):
    if not d:
        return "0.0%" if rel else "0.00"
    if rel:
        return f"{d:+.1f}%".replace("-", "−")
    return f"{d:+.2f}".replace("-", "−")


def save(name, h, body):
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {h}" width="1600" height="{2 * h}">'
        + body
        + "</svg>"
    )
    (o / "svg" / f"{name}.svg").write_text(svg, encoding="utf-8")
    p.set_viewport_size({"width": 1600, "height": h * 2})
    p.set_content("<style>body{margin:0}</style>" + svg)
    p.screenshot(path=str(o / f"assets/{name}.png"), omit_background=True)


def head(h, no, name, sub):
    return (
        r(0, 0, 800, h, bg)
        + r(26, 20, 748, 2, fg)
        + label(27, 52, no, blue)
        + ser(26, 100, name, 42)
        + t(26, 135, sub, 16.5, mut, 400)
    )


def legend(labels, size=18):
    a = ""
    for x, k, c in labels:
        a += r(x, 157, 17, 13, c) + t(x + 25, 170, k, size, fg, 500)
    return a


def cover():
    a = (
        r(0, 0, 800, 480, bg)
        + r(28, 22, 744, 3, fg)
        + label(28, 53, "QWEN4   35B-A3B    /    256-EXPERT  MOE")
        + label(772, 53, "2.06  ·  3.56  ·  4.53 BPW", fg, "end")
        + r(28, 68, 744, 1, fg)
    )
    a += ser(20, 205, "NAGI", 146) + ser(377, 153, "E27", 48, blue)
    a += t(31, 251, "11.55 · 15.05 · 19.11 GiB  (+ 10.73G PLE)", 16.5, fg, 500) + t(
        31, 283, "Three stock-GGUF MoE tiers for llama.cpp", 16.5, mut, 400
    )
    for i in range(52):
        u = i / 51
        theta = 0.35 + u * pi * 0.69
        for j in range(2):
            pts = []
            for x, y in [(-98, -69), (-2, -69), (-2, 69), (-98, 69)]:
                x = x if not j else -x
                pts.append(
                    f"{633 + x * cos(theta) - y * sin(theta):.2f},{267 - 135 * u + 0.38 * (x * sin(theta) + y * cos(theta)):.2f}"
                )
            a += f'<polygon points="{" ".join(pts)}" stroke="{blue if j else fg}" stroke-width="1.1" fill="{bg}" fill-opacity=".18"/>'
    a += r(28, 327, 744, 1, fg)
    for x, n, k in [
        (30, "18 / 18", "Sweep vs Unsloth"),
        (218, "+5.41 pp", "IFEval (p = .0016)"),
        (415, "−4.43%", "WT2 PPL (IQ2_XXS)"),
        (606, "7.4748", "19.11G Best PPL"),
    ]:
        a += ser(x, 385, n, 44, blue) + t(x, 417, k, 17.5, fg)
    a += t(
        30,
        457,
        "Sweeps Unsloth 3/3 tiers (WT2, C4, 0-trunc IFEval n=1,423) · Beats ISTA GSQ-RCO · 25 Lean 4 pillars · 0 kernels",
        14.2,
        mut,
        400,
    )
    save("cover", 480, a)


def lineup():
    h = 1042
    a = head(
        h,
        "OVERVIEW    /    THREE STOCK-GGUF MOE TIERS  ·  9-MODEL BENCHMARKED",
        "Choose your build",
        "Unmodified llama.cpp · Shared 10.73 GiB Q4 PLE · Benchmarked vs Unsloth, ISTA-DASLab & BF16",
    )
    cards = [
        {
            "accent": blue,
            "kicker": "TIER 1 · 2-BIT FLAGSHIP",
            "name": "Nagi-E27-IQ2_XXS",
            "size": "11.55 GiB",
            "bpw": "2.06 bpw core",
            "hw1": "12 GB VRAM (+ RAM PLE)",
            "hw2": "24 GB unified memory Mac",
            "rows": [
                ("WT2 PPL (vs 8.2221)", "7.8577", blue),
                ("C4 PPL (vs 11.6202)", "11.2486", blue),
                ("IFEval loose (p=.0016)", "89.81%", blue),
                ("IFEval strict (p=.0041)", "85.45%", blue),
            ],
            "vs": "Beats Unsloth (+0 B) & ISTA IQ2_S",
            "win": "4/4 IFEval p<.008 · 0 truncations",
            "tag": "−12.0% tokens · EvalPlus+ 87.28%",
        },
        {
            "accent": fg,
            "kicker": "TIER 2 · DAILY DRIVER",
            "name": "Nagi-E27-Q2_K_XL",
            "size": "15.05 GiB",
            "bpw": "3.56 bpw core",
            "hw1": "16 GB VRAM (+ RAM PLE)",
            "hw2": "24–32 GB unified memory",
            "rows": [
                ("WT2 PPL (vs 7.6569)", "7.5509", blue),
                ("C4 PPL (vs 11.0813)", "10.9415", blue),
                ("IFEval loose (n=445)", "88.76%", blue),
                ("IFEval strict (n=445)", "84.72%", blue),
            ],
            "vs": "Beats Unsloth & ISTA IQ3_XXS",
            "win": "−2.81% WT2 vs ISTA (−8.96G disk)",
            "tag": "4/4 IFEval · −12.1% tok · 0 truncs",
        },
        {
            "accent": blue,
            "kicker": "TIER 3 · 4-BIT FLAGSHIP",
            "name": "Nagi-E27-IQ4_XS",
            "size": "19.11 GiB",
            "bpw": "4.53 bpw core",
            "hw1": "24 GB VRAM (+ RAM PLE)",
            "hw2": "32+ GB unified memory",
            "rows": [
                ("WT2 PPL (vs 7.6934)", "7.4748", blue),
                ("C4 PPL (vs 11.0338)", "10.8550", blue),
                ("IFEval loose (n=497)", "89.13%", blue),
                ("IFEval strict (n=497)", "85.31%", blue),
            ],
            "vs": "vs Unsloth UD-IQ4_XS (−1.25 MiB)",
            "win": "Lowest WT2 & C4 PPL in all 9 models",
            "tag": "Law #36 v2 · 40/40 layers · 4/4 IFEval",
        },
    ]
    for idx, c in enumerate(cards):
        x = 26 + idx * 256
        w = 236
        a += (
            f'<rect x="{x}" y="160" width="{w}" height="404" fill="#f3f0e6" stroke="#dad7cc" stroke-width="1"/>'
            + r(x, 160, w, 4, c["accent"])
            + t(x + 14, 187, c["kicker"], 11.2, c["accent"], 700, "start", 1.0)
            + ser(x + 14, 220, c["name"], 21.5, fg)
            + ser(x + 14, 260, c["size"], 31, c["accent"])
            + t(x + w - 14, 258, c["bpw"], 12.5, mut, 500, "end")
            + r(x + 14, 274, w - 28, 1, "#d5d2c8")
            + t(x + 14, 297, c["hw1"], 13.5, fg, 600)
            + t(x + 14, 316, c["hw2"], 12.5, mut, 400)
            + r(x + 14, 330, w - 28, 1, "#d5d2c8")
        )
        for j, (lbl, v_str, vc) in enumerate(c["rows"]):
            ry = 355 + j * 31
            a += t(x + 14, ry, lbl, 12.0, mut, 400) + t(x + w - 14, ry, v_str, 13.8, vc, 600, "end")
        a += (
            r(x + 14, 474, w - 28, 1, "#d5d2c8")
            + t(x + 14, 497, c["vs"], 11.6, fg, 600)
            + t(x + 14, 518, c["win"], 11.6, mut, 400)
            + t(x + 14, 542, c["tag"], 11.6, c["accent"], 600)
        )

    a += r(26, 588, 748, 1.5, fg) + ser(26, 623, "Size-to-quality ladder across all three tiers", 26, fg)
    for lx, lk, lc in [
        (26, "IQ2_XXS (11.55G)", blue),
        (188, "Q2_K_XL (15.05G)", fg),
        (354, "IQ4_XS v2 (19.11G)", ochre),
    ]:
        a += r(lx, 640, 14, 11, lc) + t(lx + 20, 651, lk, 13.2, fg, 500)
    a += t(774, 651, "BF16 (0-trunc): 7.6766 WT2 · 87.02% IFEval", 11.8, mut, 400, "end")

    ladder_panels = [
        (
            26, 684, "Full WikiText-2 PPL ↓ (lower is better)", 8.5,
            [("7.8577", 7.8577, blue), ("7.5509", 7.5509, fg), ("7.4748", 7.4748, ochre)],
        ),
        (
            418, 684, "Full C4 Validation PPL ↓ (250 chunks)", 12.0,
            [("11.2486", 11.2486, blue), ("10.9415", 10.9415, fg), ("10.8550", 10.8550, ochre)],
        ),
        (
            26, 792, "Google IFEval Loose ↑ (0-trunc, n=445–497)", 100.0,
            [("89.81%", 89.81, blue), ("88.76%", 88.76, fg), ("89.13%", 89.13, ochre)],
        ),
        (
            418, 792, "Google IFEval Strict ↑ (0-trunc, n=445–497)", 100.0,
            [("85.45%", 85.45, blue), ("84.72%", 84.72, fg), ("85.31%", 85.31, ochre)],
        ),
    ]
    bar_w = 248
    for px, py, ptitle, vmax, bars in ladder_panels:
        a += t(px, py, ptitle, 15.0, fg, 600)
        for j, (v_lbl, v_num, bc) in enumerate(bars):
            by = py + 14 + j * 21
            bw = bar_w * min(v_num, vmax) / vmax
            a += (
                r(px, by, bar_w, 11, "#e6e5e0")
                + r(px, by, bw, 11, bc)
                + t(px + 356, by + 11, v_lbl, 14.5, bc if j != 1 else fg, 600, "end")
            )

    a += r(0, 902, 800, 82, fg)
    for x, k, v in [
        (28, "vs Unsloth", "18 / 18 sweep (3 tiers)"),
        (232, "vs ISTA-DASLab", "Beats IQ2_S & IQ3_XXS"),
        (434, "Paired IFEval", "1,423 pairs · p=.0018"),
        (618, "Formal proofs", "25 Lean 4 · 333 thm"),
    ]:
        a += t(x, 932, k, 13, "#abcbff", 600) + t(x, 961, v, 16.5, bg, 600)

    a += t(
        26, 1018,
        "Stock llama.cpp throughout: WT2 (580 ch) & C4 (250 ch) via llama-perplexity; Google IFEval via llama-server (temp=0, low reasoning).",
        12.5, mut, 400,
    )
    save("lineup", h, a)


def _row(suite, idx):
    return groups[suite][idx]


def iq2xxs_paired():
    sections = [
        (
            "Google IFEval (n=481) ↑",
            [
                ("IFEval", 0, "Prompt strict · p=.0041"),
                ("IFEval", 1, "Prompt loose · p=.0016"),
                ("IFEval", 2, "Inst. strict · p=.0071"),
                ("IFEval", 3, "Inst. loose · p=.0031"),
            ],
        ),
        (
            "EvalPlus (n=519) ↑",
            [
                ("EvalPlus", 0, "Overall+ · pass@2"),
                ("EvalPlus", 1, "Overall+ · avg@2"),
                ("EvalPlus", 2, "MBPP+ · pass@2"),
                ("EvalPlus", 4, "Overall Base · pass@2"),
            ],
        ),
        (
            "Language & Efficiency ↓",
            [
                ("Language modeling", 0, "WikiText-2 PPL"),
                ("Language modeling", 1, "C4 Val PPL"),
                ("Efficiency", 0, "IFEval tok / reply"),
                ("Efficiency", 2, "EvalPlus tok / reply"),
            ],
        ),
        (
            "6L Canary BF16 KL ↓",
            [
                ("Canary 6L KL", 0, "Overall 5-domain KL"),
                ("Canary 6L KL", 1, "Code KL"),
                ("Canary 6L KL", 2, "IFEval KL"),
                ("Canary 6L KL", 4, "Agentic OOD KL"),
            ],
        ),
    ]
    h = 1096
    a = head(
        h,
        "FIG. 01    /    EXTREME 2-BIT FLAGSHIP  ·  11.55 GiB (+0 B)",
        "Nagi-E27-IQ2_XXS at a glance",
        "Paired scores vs Unsloth UD-IQ2_XXS   ·   ↑ higher is better   ·   ↓ lower is better",
    ) + legend([(28, "Nagi-E27-IQ2_XXS", blue), (252, "Unsloth UD-IQ2_XXS", slate)])
    alt_parts = ["Nagi-E27-IQ2_XXS vs Unsloth UD-IQ2_XXS."]
    for i, (name, items) in enumerate(sections):
        x = 28 + 385 * (i % 2)
        y = 199 + (i // 2) * 340
        a += r(x, y, 358, 1.5, fg) + ser(x, y + 34, name, 26)
        for j, (suite, idx, k) in enumerate(items):
            _, u, v, d, unit = _row(suite, idx)
            alt_parts.append(f"{k} {u} vs {v}.")
            Y = y + 63 + 68 * j
            higher = unit == "pp"
            rel = unit == "%"
            win = (d > 0) if higher else (d < 0)
            bad = (d < 0) if higher else (d > 0)
            dc = blue if win else (red if bad else mut)
            a += t(x, Y, k, 15.5, fg, 600) + t(
                x + 358, Y, (f"{d:+.2f} pp".replace("-", "−") if higher else fmt1(d, rel)), 15, dc, 600, "end"
            )
            mx = 100.0 if higher else max(val(u), val(v))
            for m, z in enumerate([u, v]):
                bw = 250 * val(z) / mx
                a += (
                    r(x, Y + 11 + m * 18, 250, 11, "#e7e6e0")
                    + r(x, Y + 11 + m * 18, bw, 11, blue if m == 0 else slate)
                    + t(x + 358, Y + 21 + m * 18, z, 15, blue if m == 0 else fg, 600 if m == 0 else 400, "end")
                )
    a += r(0, 896, 800, 156, fg)
    for x, k, v, sub in [
        (28, "Footprint", "11.55 GiB", "+0 B · beats ISTA IQ2_S"),
        (222, "WT2 / C4 PPL", "7.86 / 11.25", "−4.43% / −3.20%"),
        (420, "IFEval Loose", "89.81%", "+5.41 pp (p=.0016)"),
        (615, "0-Trunc Ceiling", "16K Audited", "−12.0% tok · 99.6% 0-loop"),
    ]:
        a += t(x, 932, k, 13, "#abcbff", 600) + ser(x, 982, v, 34, bg) + t(x, 1016, sub, 13.5, "#ccd8f2")
    a += t(
        26, h - 18,
        "Accuracy bars span 0–100%; perplexity, tokens and KL use zero-based scale. All 4/4 IFEval metrics p < 0.008 (0 truncations).",
        13.2, mut, 400,
    )
    save("iq2xxs_paired", h, a)
    return " ".join(alt_parts)


def bar_panel(fname, fig_no, title, sub, rows, footer1, footer2, higher=True, labels=None, ref_lines=None):
    step = 84
    h = 254 + len(rows) * step
    if labels is None:
        labels = [(28, "Nagi-E27-IQ2_XXS", blue), (252, "Unsloth UD-IQ2_XXS", slate)]
    lsize = 15.5 if len(labels) >= 3 else 18
    a = head(h, fig_no, title, sub) + legend(labels, size=lsize)
    a += t(773, 170, "Higher is better" if higher else "Lower is better", 15.5 if len(labels) >= 3 else 17, mut, 500, "end")
    for j, (k, x, y, d, unit) in enumerate(rows):
        Y = 212 + j * step
        rel = unit == "%"
        win = (d > 0) if higher else (d < 0)
        bad = (d < 0) if higher else (d > 0)
        dc = blue if win else (red if bad else mut)
        dtxt = (f"{d:+.2f} pp".replace("-", "−") if unit == "pp" else fmt1(d, rel))
        a += t(28, Y, k, 18.8, fg, 600) + t(772, Y, dtxt, 17.5, dc, 600, "end")
        mx = 100.0 if unit == "pp" else max(val(x), val(y))
        for m, z in enumerate([x, y]):
            w = 613 * val(z) / mx
            a += (
                r(28, Y + 12 + m * 22, 613, 14, "#e7e6e0")
                + r(28, Y + 12 + m * 22, w, 14, blue if m == 0 else slate)
                + t(772, Y + 25 + m * 22, z, 18.5, blue if m == 0 else fg, 600 if not m else 400, "end")
            )
        if ref_lines and j in ref_lines:
            rv, rlbl = ref_lines[j]
            rx = 28 + 613 * rv / mx
            a += f'<line x1="{rx:.1f}" y1="{Y + 8}" x2="{rx:.1f}" y2="{Y + 52}" stroke="{ochre}" stroke-width="2" stroke-dasharray="4,3"/>'
            a += t(rx - 5, Y + 64, rlbl, 11.5, ochre, 600, "end")
    a += t(28, h - 42, footer1, 13.0, mut, 400) + t(28, h - 19, footer2, 13.0, mut, 400)
    save(fname, h, a)


def ppl_ladder_9models():
    """Publication-grade 9-model WT2 & C4 perplexity ladder: Nagi vs Unsloth vs ISTA-DASLab vs BF16."""
    models = [
        ("Nagi-E27-IQ4_XS (v2)", "19.11G + 10.7G Q4", 7.4748, 10.8550, blue, True),
        ("Nagi-E27-Q2_K_XL", "15.05G + 10.7G Q4", 7.5509, 10.9415, blue, True),
        ("Unsloth UD-Q2_K_XL (UD 3.5)", "15.05G + 10.7G Q4", 7.6569, 11.0813, slate, False),
        ("BF16 Reference (Unsloth GGUF)", "66.92G + 38.1G BF16", 7.6766, 11.0426, ochre, False),
        ("Unsloth UD-IQ4_XS (Dec-07)", "19.11G + 10.7G Q4", 7.6934, 11.0338, slate, False),
        ("ISTA GSQ-RCO IQ3_XXS", "14.47G + 20.3G Q8", 7.7690, 11.1791, teal, False),
        ("Nagi-E27-IQ2_XXS", "11.55G + 10.7G Q4", 7.8577, 11.2486, blue, True),
        ("ISTA GSQ-RCO IQ2_S", "12.47G + 20.3G Q8", 7.9271, 11.3744, teal, False),
        ("Unsloth UD-IQ2_XXS", "11.55G + 10.7G Q4", 8.2221, 11.6202, slate, False),
    ]
    h = 772
    a = head(
        h,
        "FIG. 06    /    LANGUAGE MODELING  ·  9-MODEL MATRIX (WT2 & C4)",
        "Perplexity vs Unsloth, ISTA-DASLab & BF16",
        "Stock /app/llama-perplexity (-c 512 -ngl 99 -fa on -b 512) · WikiText-2 (580 ch) & C4 Val (250 ch)",
    )
    a += legend([
        (28, "Nagi-E27 (Ours)", blue),
        (194, "Unsloth", slate),
        (302, "ISTA GSQ-RCO", teal),
        (466, "BF16 Ref", ochre),
    ], size=15.5)
    a += t(774, 170, "Lower is better ↓", 15.0, mut, 500, "end")

    # Column headers
    a += r(26, 194, 748, 1.5, fg)
    a += t(28, 217, "Model (sorted by WikiText-2 PPL)", 14.5, fg, 600)
    a += t(334, 217, "WT2 PPL ↓ (scale 7.2–8.3)", 14.5, fg, 600)
    a += t(566, 217, "C4 Val PPL ↓ (scale 10.5–11.8)", 14.5, fg, 600)
    a += r(26, 226, 748, 1, line)

    y0 = 248
    step = 48
    wt_min, wt_max = 7.20, 8.35
    c4_min, c4_max = 10.50, 11.80
    bar_w = 148

    # Vertical dashed BF16 reference lines
    bf_wt_x = 334 + bar_w * (7.6766 - wt_min) / (wt_max - wt_min)
    bf_c4_x = 566 + bar_w * (11.0426 - c4_min) / (c4_max - c4_min)
    a += f'<line x1="{bf_wt_x:.1f}" y1="230" x2="{bf_wt_x:.1f}" y2="{y0 + len(models)*step - 8}" stroke="{ochre}" stroke-width="1.3" stroke-dasharray="4,3"/>'
    a += f'<line x1="{bf_c4_x:.1f}" y1="230" x2="{bf_c4_x:.1f}" y2="{y0 + len(models)*step - 8}" stroke="{ochre}" stroke-width="1.3" stroke-dasharray="4,3"/>'

    for i, (name, sz, wt, c4, col, is_ours) in enumerate(models):
        y = y0 + i * step
        if is_ours:
            a += r(26, y - 16, 748, 42, "#eef3fb")
        a += t(32, y + 3, name, 14.5, blue if is_ours else fg, 700 if is_ours else 500)
        a += t(32, y + 19, sz, 11.8, mut, 400)

        w_wt = bar_w * max(0.04, (wt - wt_min) / (wt_max - wt_min))
        a += (
            r(334, y - 2, bar_w, 13, "#e4e3dd")
            + r(334, y - 2, w_wt, 13, col)
            + t(546, y + 9, f"{wt:.4f}", 14.5, col if is_ours else fg, 700 if is_ours else 500, "end")
        )
        w_c4 = bar_w * max(0.04, (c4 - c4_min) / (c4_max - c4_min))
        a += (
            r(566, y - 2, bar_w, 13, "#e4e3dd")
            + r(566, y - 2, w_c4, 13, col)
            + t(772, y + 9, f"{c4:.4f}", 14.5, col if is_ours else fg, 700 if is_ours else 500, "end")
        )

    a += r(26, 682, 748, 1, line)
    a += t(
        28, 707,
        "Sweeps 3/3 Unsloth tiers on WT2 & C4; beats ISTA IQ2_S (−10.46 GiB disk) & IQ3_XXS (−2.81% WT2, −8.96 GiB).",
        12.0, fg, 600,
    )
    a += t(
        28, 730,
        "BF16 note (7.6766 WT2 / 11.0426 C4, verified 580/250 ch): Dec-28 UD 3.5 non-MoE compensation shifts scaffold",
        11.8, mut, 400,
    )
    a += t(
        28, 750,
        "PPL ~−0.20 below raw BF16 (Law #36); Nagi-ACT MoE cuts PPL further on the exact same scaffold. Dashed = BF16.",
        11.8, mut, 400,
    )
    save("ppl_ladder_all3", h, a)


def law35_ablation():
    a = head(
        408,
        "FIG. 07    /    BOUNDARY LAW #35  ·  SHRINKAGE ABLATION",
        "Bitrate-adaptive OOD correlation shrinkage",
        "Uniform aggressive η_floor = 0.12 (v1)   →   Tier-adaptive η_floor = 0.30 / 0.50 / 0.62 (v2)",
    )
    for j, (name, n1, n2, delta, sub, c) in enumerate(
        [
            ("L20 Semantic Layer", "0 / 3", "3 / 3", "+3 tiers", "Flipped all 3 tiers to PASS", blue),
            ("IQ2_XXS 40L Accept", "50%", "97.5%", "39 / 40", "−29.10% 40L guard loss", blue),
            ("IQ4_XS 40L Accept", "17%", "100%", "40 / 40", "0 OOD agentic regressions", blue),
        ]
    ):
        x = 26 + 255 * j
        a += (
            r(x, 165, 233, 1, mut)
            + t(x, 198, name, 20, fg, 600)
            + ser(x, 265, delta, 44, c)
            + t(x, 309, n1 + "  →  " + n2, 18.5, fg)
            + t(x, 338, sub, 15.5, mut)
        )
    a += t(
        26, 382,
        "At 3–4 bit where base MSE is 5×–20× smaller, aggressive η=0.18 overfits narrow-cal correlations onto OOD agentic.",
        13.5, mut, 400,
    )
    save("law35_ablation", 408, a)


cover()
lineup()
alt_iq2_paired = iq2xxs_paired()
bar_panel(
    "iq2xxs_ifeval",
    "FIG. 02    /    GOOGLE IFEVAL  ·  11.55 GiB (n = 481 PAIRED · 16K AUDITED)",
    "Instruction following (IQ2_XXS)",
    "481 paired prompts (0 truncations) · temp=0.0, low reasoning · 4/4 p < 0.008",
    groups["IFEval"],
    "Loose: 89.81% vs 84.41% (+5.41 pp, 45–19, p=.0016). Strict: 85.45% vs 80.25% (+5.20 pp, 48–23, p=.0041).",
    "BF16 ref (16K, 0 truncs, n=516): 82.95% strict / 87.02% loose. Unsloth IQ2_XXS drops −2.94 pp below BF16; Nagi holds parity.",
    higher=True,
    ref_lines={0: (82.95, "BF16 83.0%"), 1: (87.02, "BF16 87.0%")},
)
bar_panel(
    "iq2xxs_evalplus",
    "FIG. 03    /    EVALPLUS  ·  11.55 GiB",
    "Code generation (EvalPlus)",
    "519 paired tasks (1,008 samples, n=2) in 1,316s H200 · temp=0.6, top_p=0.95",
    groups["EvalPlus"],
    "Scale 0–100%. Overall+: 16–14 (+0.39 pp, p=.856); MBPP+: 11–9 (+0.56 pp); Base: 6–10 (−0.77 pp, p=.454).",
    "Efficiency: Nagi 290.1 vs Unsloth 375.5 tok/reply (−22.7%), 39 vs 59 errors (−33.9%), 99.90% vs 99.80% zero-loop.",
    higher=True,
)
bar_panel(
    "iq2xxs_canary_kl",
    "FIG. 04    /    BF16 FIDELITY  ·  6-LAYER CANARY (ZERO KKT)",
    "5-domain BF16 KL divergence",
    "80 × 1,024 holdout tokens (5 zero-leak domains, OOD agentic) · 5/40 layers",
    groups["Canary 6L KL"],
    "Zero-based scale per pair. Only 5 of 40 layers modified (12.5% of model, zero KKT reallocation yet).",
    "All 5 domains + p99 (−11.33%) + p99.9 (−0.96%) improved simultaneously under Boundary Law #35 (η_floor = 0.30).",
    higher=False,
)
bar_panel(
    "ifeval_all3",
    "FIG. 05    /    GOOGLE IFEVAL  ·  ALL THREE TIERS (1,423 PAIRED · 0 TRUNCATIONS)",
    "Instruction following across all tiers",
    "16K-ceiling audited (0 truncations on all 7 models) + BF16 reference (ochre dashed)",
    groups["IFEval All Tiers"],
    "12/12 IFEval sweep across all 3 tiers (pooled n=1,423: strict 123–78 p=.0018, loose 108–70 p=.0054).",
    "BF16 ref (16K, 0 truncs, n=516): 82.95% strict / 87.02% loose (13/14 rescued from 4K cut). All 3 Nagi tiers match BF16 (p>.11).",
    higher=True,
    labels=[(28, "Nagi-E27 (Ours)", blue), (208, "Unsloth (Same Size)", slate), (422, "BF16 Ref (dashed)", ochre)],
    ref_lines={
        0: (82.95, "BF16 83.0%"),
        1: (87.02, "BF16 87.0%"),
        2: (82.95, "BF16 83.0%"),
        3: (87.02, "BF16 87.0%"),
        4: (82.95, "BF16 83.0%"),
        5: (87.02, "BF16 87.0%"),
    },
)
ppl_ladder_9models()
law35_ablation()

alt_map = {
    "{{iq2xxs_paired}}": f"![{alt_iq2_paired}](assets/iq2xxs_paired.png)",
    "{{iq2xxs_ifeval}}": "![Google IFEval 481 paired prompts (16K audited, 0 truncations): Nagi-E27-IQ2_XXS vs Unsloth UD-IQ2_XXS. Prompt strict 85.45% vs 80.25% (+5.20 pp, p=.0041), Prompt loose 89.81% vs 84.41% (+5.41 pp, p=.0016), Inst strict 90.99% vs 88.05% (p=.0071), Inst loose 93.38% vs 90.75% (p=.0031), BF16 82.95%/87.02%](assets/iq2xxs_ifeval.png)",
    "{{iq2xxs_evalplus}}": "![EvalPlus 519 paired problems: Nagi-E27-IQ2_XXS vs Unsloth UD-IQ2_XXS. Overall+ pass@2 87.28% vs 86.90%, MBPP+ 85.15% vs 84.59%, HumanEval+ 91.98% vs 91.98%, Base 97.11% vs 97.88%, −22.7% fewer tokens](assets/iq2xxs_evalplus.png)",
    "{{iq2xxs_canary_kl}}": "![6-layer 5-domain BF16 KL canary: Nagi-E27-IQ2_XXS cuts overall KL −6.85%, Code −20.89%, IFEval −8.47%, FineWeb −5.01%, OOD Agentic −4.34%, Math −3.68%, p99 −11.33%](assets/iq2xxs_canary_kl.png)",
    "{{ifeval_all3}}": "![Google IFEval across all 3 tiers (1,423 zero-truncation paired prompts, 16K audited) vs Unsloth and BF16: IQ2_XXS 89.81% vs 84.41% (p=.0016), Q2_K_XL 88.76% vs 86.97%, IQ4_XS v2 89.13% vs 88.33%, BF16 87.02%](assets/ifeval_all3.png)",
    "{{ppl_ladder_all3}}": "![9-model WikiText-2 and C4 perplexity matrix comparing 3 Nagi-E27 builds, 3 Unsloth builds, 2 ISTA-DASLab GSQ-RCO builds, and BF16 reference](assets/ppl_ladder_all3.png)",
    "{{law35_ablation}}": "![Boundary Law #35 ablation: Tier-adaptive shrinkage η_floor=0.30/0.50/0.62 flips L20 from 0/3 to 3/3 and raises 40L acceptance to 97.5% IQ2_XXS and 100% IQ4_XS](assets/law35_ablation.png)",
}

md = (root / "card.md.in").read_text(encoding="utf-8")
for k, v in alt_map.items():
    md = md.replace(k, v)
files = re.findall(r"\]\((assets/[^)]+\.png)\)", md)
expected_assets = 9
unresolved = re.findall(r"\{\{[a-zA-Z0-9_]+\}\}", md)
if len(set(files)) != expected_assets or unresolved:
    raise ValueError(f"Asset mismatch: got {len(set(files))}, expected {expected_assets}, unresolved={unresolved}")

(o / "README.md").write_text(md, encoding="utf-8")
with zipfile.ZipFile(o / "card.zip", "w", zipfile.ZIP_DEFLATED) as archive:
    for name in ["README.md", *files]:
        archive.write(o / name, name)

body = markdown.markdown(
    md.split("---\n", 2)[2].replace("<details>", '<details markdown="1">'),
    extensions=["fenced_code", "md_in_html", "tables"],
)
body = re.sub(
    "<h2>(.*?)</h2>",
    lambda m: '<h2 id="' + re.sub("[^a-z0-9 -]", "", m[1].lower()).replace(" ", "-") + '">' + m[1] + "</h2>",
    body,
)
page = (
    """<!doctype html><html lang="en"><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>NAGI E27 • Qwen4-35B-A3B model card</title><style>
body{margin:20px auto;max-width:850px;padding:0 18px 64px;color:#23324a;font:17px/1.6 system-ui;overflow-wrap:anywhere}
img{max-width:100%;vertical-align:middle}pre{overflow:auto;background:#f5f5f5;padding:12px}a{color:#1647aa}
table{border-collapse:collapse;width:100%;font-size:14px;display:block;overflow-x:auto}
th,td{border:1px solid #d9d6cc;padding:6px 8px;text-align:left}th{background:#f3f0e6}
details{border:1px solid #d9d6cc;background:#faf8f1;padding:10px 14px;margin:14px 0}
summary{cursor:pointer;font-weight:600;color:#101f39}
</style><main>"""
    + body
    + "</main></html>"
)
(o / "index.html").write_text(page, encoding="utf-8")

p.route("https://**", lambda route: route.abort())
p.goto((o / "index.html").as_uri())
for width in (390, 940):
    p.set_viewport_size({"width": width, "height": 900})
    if not p.evaluate("() => document.documentElement.scrollWidth <= innerWidth"):
        raise RuntimeError(f"Collapsed preview overflow at {width}px")
    ok = p.evaluate(f"""async () => {{
      document.querySelectorAll('details').forEach(d => d.open = true);
      const imgs = [...document.querySelectorAll('img[src^="assets/"]')];
      await Promise.all(imgs.map(i => i.complete ? Promise.resolve() : new Promise(res => {{ i.onload = res; i.onerror = res; }})));
      return document.documentElement.scrollWidth <= innerWidth && imgs.filter(i => i.naturalWidth === 1600).length === {expected_assets};
    }}""")
    p.evaluate("() => document.querySelectorAll('details').forEach(d => d.open = false)")
    if not ok:
        raise RuntimeError(f"Expanded preview failed at {width}px")

print(b.version, o / "index.html", f"({expected_assets} assets @ 1600px verified; collapsed + expanded)")
b.close()
pw.stop()
