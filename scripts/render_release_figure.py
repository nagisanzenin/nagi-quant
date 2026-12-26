"""Render a clean, classic Blue & White publication-grade 2x Retina (2880x1620) benchmark figure via HTML/SVG + Chrome."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DEFAULT_OUT = Path("docs/figures/e20_nagi_iq2_xxs_benchmark.png")

E20_DEFAULT_DATA: dict = {
    "eyebrow": "NAGI-CDQ E20 · UNMODIFIED STOCK LLAMA.CPP · SUB-10 GiB 2-BIT RELEASE",
    "title": "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS (E20)",
    "meta_html": (
        "<strong>9.9998 GiB</strong> (&minus;3.25 MiB vs Unsloth) &middot; 3.084 vs 3.085 BPW &middot; "
        "Plan A1 + Tail-OPKL &middot; Gold n=3 (<strong>2,792/2,792</strong>)"
    ),
    "legend_nagi": "Nagi E20 (9.9998 GiB)",
    "legend_unsloth": "Unsloth UD-IQ2_XXS (10.0029 GiB)",
    "left_title": "Distribution Fidelity: val_128 BF16 Teacher KL (12/12 Wins)",
    "right_title": "Full Paired Gold n=3 (2,792/2,792, T=0.6, max_tok=8192)",
    "kpis": [
        {
            "label": "Exact GGUF Size",
            "value": "9.9998 GiB",
            "sub": "< 10 GiB (−3.25 MiB)",
        },
        {
            "label": "BF16 Teacher KL",
            "value": "−18.5%",
            "sub": "12/12 val_128 (131K tok)",
        },
        {
            "label": "Completion Tokens",
            "value": "−8.4%",
            "sub": "974.5K vs 1,064.3K tok",
        },
        {
            "label": "Loop Stability",
            "value": "0/492 HE",
            "sub": "1/2,792 total (0.036%)",
        },
        {
            "label": "Runtime Parity",
            "value": "100% Stock",
            "sub": "llama.cpp · 3/3 logits",
        },
    ],
    "kl_rows": [
        {"name": "Composite (6-ch)", "nagi": 0.122499, "unsloth": 0.150222, "delta": "−18.5%", "is_summary": True},
        {"name": "FineWeb-Edu (OOD)", "nagi": 0.072635, "unsloth": 0.082065, "delta": "−11.5%"},
        {"name": "College STEM", "nagi": 0.036617, "unsloth": 0.038652, "delta": "−5.3%"},
        {"name": "Harmony Math", "nagi": 0.061113, "unsloth": 0.082312, "delta": "−25.8%"},
        {"name": "Harmony Code", "nagi": 0.080350, "unsloth": 0.111276, "delta": "−27.8%"},
        {"name": "Harmony Sci/Chat", "nagi": 0.097668, "unsloth": 0.117211, "delta": "−16.7%"},
        {"name": "Harmony Ctrl ≥200k", "nagi": 0.184427, "unsloth": 0.283905, "delta": "−35.0%"},
    ],
    "tail_pills": [
        {"k": "FineWeb p99 Tail", "v": "0.813 vs 0.931", "d": "−12.6% lower"},
        {"k": "FineWeb KL > 1", "v": "0.71% vs 0.88%", "d": "−19.6% lower"},
        {"k": "FineWeb Margin", "v": "0.259 vs 0.303", "d": "−14.7% lower"},
    ],
    "downstream_rows": [
        {
            "name": "3-Bench Macro avg@3",
            "sub": "2,792/2,792 · tied (perm p=0.216)",
            "nagi": 94.64,
            "unsloth": 95.08,
            "nagi_str": "94.64%",
            "unsloth_str": "95.08%",
            "delta_str": "−0.44 pp",
            "delta_kind": "neg",
            "is_summary": True,
        },
        {
            "name": "MMLU-Pro STEM (maj@3)",
            "sub": "pass@1: 89.0% vs 87.0% (+2.00 pp)",
            "nagi": 90.50,
            "unsloth": 88.50,
            "nagi_str": "90.50%",
            "unsloth_str": "88.50%",
            "delta_str": "+2.00 pp",
            "delta_kind": "pos",
        },
        {
            "name": "MMLU-Pro STEM (avg@3)",
            "sub": "600 gens · BF16 n=1 ref: 87.5%",
            "nagi": 88.00,
            "unsloth": 88.17,
            "nagi_str": "88.00%",
            "unsloth_str": "88.17%",
            "delta_str": "−0.17 pp",
            "delta_kind": "neg",
            "bf16_ref": 87.50,
        },
        {
            "name": "MATH-500 (avg@3)",
            "sub": "maj@3: 98.0% vs 98.4% · 1 loop",
            "nagi": 96.73,
            "unsloth": 97.47,
            "nagi_str": "96.73%",
            "unsloth_str": "97.47%",
            "delta_str": "−0.73 pp",
            "delta_kind": "neg",
        },
        {
            "name": "HumanEval (avg@3)",
            "sub": "maj@3 100% · pass@1 99.39% · 0 loops",
            "nagi": 99.19,
            "unsloth": 99.59,
            "nagi_str": "99.19%",
            "unsloth_str": "99.59%",
            "delta_str": "−0.41 pp",
            "delta_kind": "neg",
        },
        {
            "name": "Strict JSON Schema (200)",
            "sub": "200/200 strict pass · 0 truncations",
            "nagi": 100.0,
            "unsloth": 100.0,
            "nagi_str": "100.0%",
            "unsloth_str": "100.0%",
            "delta_str": "TIE",
            "delta_kind": "tie",
        },
    ],
    "ds_note": "Pure Macro maj@3 (MATH/MMLU/HE 100%): 96.17% vs 95.63% (+0.53 pp) · pass@1: 94.73% vs 94.86% (−0.13 pp)",
    "footer_left": (
        "Paired Gold n=3 (2,792/2,792, T=0.6, max_tok=8192, 50K perm) "
        "&middot; 8/8 kill gates &middot; verify_logits 3/3 (max_lp_diff=0.0130)"
    ),
}


def _build_html(data: dict) -> str:
    kpis = data["kpis"]
    rows = data["downstream_rows"]
    kl_rows = data["kl_rows"]
    tail_pills = data.get("tail_pills", [])
    ds_note = data.get("ds_note", "")

    kpi_html = [
        f'<div class="kpi">'
        f'  <div class="kpi-lbl">{k["label"]}</div>'
        f'  <div class="kpi-val">{k["value"]}</div>'
        f'  <div class="kpi-sub">{k["sub"]}</div>'
        f'</div>'
        for k in kpis
    ]

    # Panel A (Left): Held-Out BF16 Teacher KL (true 0.00 .. 0.30 baseline)
    kl_max = 0.30
    kl_max_w = 278.0

    def _w_kl(val: float) -> float:
        return min(kl_max_w, max(4.0, (val / kl_max) * kl_max_w))

    kl_grid = "".join(
        f'<line x1="{_w_kl(t):.1f}" y1="0" x2="{_w_kl(t):.1f}" y2="34" stroke="#E2E8F0" stroke-width="1"/>'
        for t in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
    )
    kl_html = []
    for k in kl_rows:
        is_sum = bool(k.get("is_summary", False))
        cls = "kl-row kl-summary" if is_sum else "kl-row"
        nw = _w_kl(float(k["nagi"]))
        uw = _w_kl(float(k["unsloth"]))
        bar_col = "#1E40AF" if is_sum else "#2563EB"
        svg = (
            f'<svg width="356" height="34" viewBox="0 0 356 34" xmlns="http://www.w3.org/2000/svg">'
            f'{kl_grid}'
            f'<line x1="0.5" y1="0" x2="0.5" y2="34" stroke="#94A3B8" stroke-width="1"/>'
            f'<rect x="1" y="4" width="{nw:.1f}" height="11" rx="2" fill="{bar_col}"/>'
            f'<rect x="1" y="19" width="{uw:.1f}" height="11" rx="2" fill="#94A3B8" opacity="0.58"/>'
            f'<text x="{nw + 8:.1f}" y="13.2" font-family="SF Mono, Menlo, monospace" font-size="11.5" font-weight="700" fill="{bar_col}">{k["nagi"]:.4f}</text>'
            f'<text x="{uw + 8:.1f}" y="28.2" font-family="SF Mono, Menlo, monospace" font-size="10.8" fill="#64748B">{k["unsloth"]:.4f}</text>'
            f'</svg>'
        )
        kl_html.append(
            f'<div class="{cls}">'
            f'  <div class="kl-lbl">{k["name"]}</div>'
            f'  <div class="viz">{svg}</div>'
            f'  <div class="delta-wrap"><span class="delta d-pos">{k["delta"]}</span></div>'
            f'</div>'
        )

    kl_ticks = "".join(
        f'<span style="left:{_w_kl(t):.1f}px">{t:.2f}</span>' for t in (0.00, 0.10, 0.20, 0.30)
    )

    pills_html = ""
    if tail_pills:
        pills_html = '<div class="tail-strip">' + "".join(
            f'<div class="tail-pill"><span class="tp-k">{p["k"]}</span>'
            f'<span class="tp-v">{p["v"]}</span>'
            f'<span class="tp-d">{p["d"]}</span></div>'
            for p in tail_pills
        ) + "</div>"

    # Panel B (Right): Paired Gold n=3 accuracy (80% .. 100% scale)
    lo, hi = 80.0, 100.0
    bar_max_w = 258.0

    def _w_ds(val: float) -> float:
        return max(6.0, (max(lo, min(hi, val)) - lo) / (hi - lo) * bar_max_w)

    ds_grid = "".join(
        f'<line x1="{_w_ds(t):.1f}" y1="0" x2="{_w_ds(t):.1f}" y2="40" stroke="#E2E8F0" stroke-width="1"/>'
        for t in (85, 90, 95, 100)
    )
    ds_html = []
    for r in rows:
        is_avg = bool(r.get("is_summary", False))
        cls = "row row-summary" if is_avg else "row"
        nw = _w_ds(float(r["nagi"]))
        uw = _w_ds(float(r["unsloth"]))
        d_cls = "d-pos" if r["delta_kind"] == "pos" else ("d-neg" if r["delta_kind"] == "neg" else "d-tie")
        bf16_line = ""
        if r.get("bf16_ref") is not None:
            bx = _w_ds(float(r["bf16_ref"]))
            bf16_line = (
                f'<line x1="{bx:.1f}" y1="2" x2="{bx:.1f}" y2="38" '
                f'stroke="#0F4C81" stroke-width="1.35" stroke-dasharray="3,2.5" opacity="0.78"/>'
            )
        bar_fill = "#1E40AF" if is_avg else "#2563EB"
        svg = (
            f'<svg width="332" height="40" viewBox="0 0 332 40" xmlns="http://www.w3.org/2000/svg">'
            f'{ds_grid}'
            f'<line x1="0.5" y1="0" x2="0.5" y2="40" stroke="#94A3B8" stroke-width="1"/>'
            f'<rect x="1" y="5" width="{nw:.1f}" height="12.5" rx="2" fill="{bar_fill}"/>'
            f'<rect x="1" y="22.5" width="{uw:.1f}" height="12.5" rx="2" fill="#94A3B8" opacity="0.58"/>'
            f'{bf16_line}'
            f'<text x="{nw + 8:.1f}" y="15.2" font-family="SF Mono, Menlo, monospace" font-size="12" font-weight="700" fill="#0B2545">{r["nagi_str"]}</text>'
            f'<text x="{uw + 8:.1f}" y="32.5" font-family="SF Mono, Menlo, monospace" font-size="11.2" fill="#64748B">{r["unsloth_str"]}</text>'
            f'</svg>'
        )
        sub_html = f'<div class="sub">{r["sub"]}</div>' if r.get("sub") else ""
        ds_html.append(
            f'<div class="{cls}">'
            f'  <div class="lbl"><div class="name">{r["name"]}</div>{sub_html}</div>'
            f'  <div class="viz">{svg}</div>'
            f'  <div class="delta-wrap"><span class="delta {d_cls}">{r["delta_str"]}</span></div>'
            f'</div>'
        )

    ds_ticks = "".join(
        f'<span style="left:{_w_ds(t):.1f}px">{t}%</span>' for t in (80, 85, 90, 95, 100)
    )
    ds_note_html = f'<div class="ds-note">{ds_note}</div>' if ds_note else ""

    n_kpis = len(kpis)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1440px;
    height: 810px;
    overflow: hidden;
    background: #FFFFFF;
    color: #0F172A;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
    font-variant-numeric: tabular-nums;
  }}
  .top-bar {{
    width: 1440px;
    height: 5px;
    background: linear-gradient(90deg, #0B2545 0%, #1E40AF 50%, #2563EB 100%);
  }}
  .page {{
    width: 1440px;
    height: 805px;
    padding: 24px 44px 20px 44px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}

  /* Header */
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 12px;
    border-bottom: 1.5px solid #CBD5E1;
  }}
  .eyebrow {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #1E40AF;
    margin-bottom: 4px;
  }}
  h1 {{
    font-size: 29px;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #0B2545;
    line-height: 1.1;
  }}
  .meta {{
    margin-top: 5px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.6px;
    color: #475569;
    white-space: nowrap;
  }}
  .meta strong {{ color: #0B2545; font-weight: 700; }}
  .legend {{
    display: flex;
    gap: 18px;
    align-items: center;
    padding: 8px 14px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    font-size: 12.2px;
  }}
  .leg {{ display: flex; align-items: center; gap: 7px; white-space: nowrap; }}
  .sw-n {{ width: 14px; height: 10px; border-radius: 2px; background: #2563EB; display: inline-block; }}
  .sw-u {{ width: 14px; height: 10px; border-radius: 2px; background: #94A3B8; opacity: 0.58; display: inline-block; }}
  .sw-b {{ width: 14px; height: 0; border-top: 2px dashed #0F4C81; display: inline-block; }}
  .leg-n {{ font-weight: 700; color: #0B2545; }}
  .leg-u {{ color: #475569; font-weight: 500; }}

  /* KPI Strip */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat({n_kpis}, 1fr);
    gap: 14px;
    margin-top: 14px;
  }}
  .kpi {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #1E40AF;
    border-radius: 6px;
    padding: 10px 14px;
  }}
  .kpi-lbl {{
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #475569;
  }}
  .kpi-val {{
    margin-top: 3px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 21.5px;
    font-weight: 800;
    color: #0B2545;
    letter-spacing: -0.02em;
  }}
  .kpi-sub {{
    margin-top: 2px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.8px;
    color: #1E40AF;
    font-weight: 600;
  }}

  /* Main 2-panel body */
  .main {{
    display: grid;
    grid-template-columns: 626px 1px 1fr;
    gap: 28px;
    flex: 1;
    padding: 16px 0 10px 0;
    align-items: start;
  }}
  .v-rule {{ background: #E2E8F0; width: 1px; height: 100%; }}

  .sec-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 10px;
  }}
  .sec-title {{
    font-size: 14.2px;
    font-weight: 800;
    letter-spacing: -0.01em;
    color: #0B2545;
  }}
  .sec-dir {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.8px;
    font-weight: 600;
    color: #1E40AF;
    background: #EFF6FF;
    padding: 2px 8px;
    border-radius: 99px;
    border: 1px solid #DBEAFE;
    white-space: nowrap;
  }}

  /* Left Panel (KL) */
  .kl-row {{
    display: grid;
    grid-template-columns: 166px 360px 84px;
    align-items: center;
    padding: 7px 8px;
    border-bottom: 1px solid #F1F5F9;
  }}
  .kl-row:last-of-type {{ border-bottom: none; }}
  .kl-summary {{
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 5px;
    margin-bottom: 4px;
  }}
  .kl-lbl {{ font-size: 12.8px; font-weight: 700; color: #0F172A; }}
  .kl-summary .kl-lbl {{ color: #0B2545; font-weight: 800; }}

  /* Right Panel (Gold n=3) */
  .row {{
    display: grid;
    grid-template-columns: 230px 338px 86px;
    align-items: center;
    padding: 8px 8px;
    border-bottom: 1px solid #F1F5F9;
  }}
  .row:last-of-type {{ border-bottom: none; }}
  .row-summary {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-radius: 5px;
    margin-bottom: 4px;
  }}
  .name {{ font-size: 13.2px; font-weight: 700; color: #0F172A; }}
  .row-summary .name {{ color: #0B2545; font-weight: 800; }}
  .sub {{
    margin-top: 2px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.2px;
    color: #64748B;
  }}
  .viz {{ display: flex; align-items: center; }}
  .delta-wrap {{ text-align: right; }}
  .delta {{
    display: inline-block;
    padding: 3px 8px;
    border-radius: 4px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.6px;
    font-weight: 700;
  }}
  .d-pos {{ color: #1E40AF; background: #EFF6FF; border: 1px solid #BFDBFE; }}
  .d-tie {{ color: #334155; background: #F1F5F9; border: 1px solid #CBD5E1; }}
  .d-neg {{ color: #475569; background: #F8FAFC; border: 1px solid #CBD5E1; }}

  .axis {{
    position: relative;
    height: 18px;
    border-top: 1px solid #CBD5E1;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.4px;
    color: #64748B;
    margin-top: 4px;
  }}
  .axis span {{ position: absolute; top: 4px; transform: translateX(-50%); }}
  .axis-kl {{ margin-left: 174px; width: 278px; }}
  .axis-ds {{ margin-left: 238px; width: 258px; }}

  .tail-strip {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: 14px;
  }}
  .tail-pill {{
    background: #F8FAFC;
    border: 1px solid #DBEAFE;
    border-radius: 5px;
    padding: 8px 10px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}
  .tp-k {{ font-size: 10px; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; }}
  .tp-v {{ font-family: "SF Mono", Menlo, monospace; font-size: 12px; font-weight: 700; color: #0B2545; }}
  .tp-d {{ font-family: "SF Mono", Menlo, monospace; font-size: 10.8px; font-weight: 700; color: #1E40AF; }}

  .ds-note {{
    margin-top: 14px;
    padding: 10px 12px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-left: 3px solid #1E40AF;
    border-radius: 4px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.2px;
    color: #334155;
    white-space: nowrap;
  }}

  /* Footer */
  .footer {{
    border-top: 1px solid #CBD5E1;
    padding-top: 9px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.4px;
    color: #475569;
  }}
  .footer-url {{ color: #1E40AF; font-weight: 700; white-space: nowrap; margin-left: 16px; }}
</style>
</head>
<body>
<div class="top-bar"></div>
<div class="page">
  <div class="header">
    <div>
      <div class="eyebrow">{data["eyebrow"]}</div>
      <h1>{data["title"]}</h1>
      <div class="meta">{data["meta_html"]}</div>
    </div>
    <div class="legend">
      <span class="leg"><span class="sw-n"></span><span class="leg-n">{data["legend_nagi"]}</span></span>
      <span class="leg"><span class="sw-u"></span><span class="leg-u">{data["legend_unsloth"]}</span></span>
      <span class="leg"><span class="sw-b"></span><span class="leg-u">BF16 Ref (51.9 GiB)</span></span>
    </div>
  </div>

  <div class="kpi-grid">{"".join(kpi_html)}</div>

  <div class="main">
    <div>
      <div class="sec-head">
        <span class="sec-title">{data["left_title"]}</span>
        <span class="sec-dir">lower is better &darr;</span>
      </div>
      {"".join(kl_html)}
      <div class="axis axis-kl">{kl_ticks}</div>
      {pills_html}
    </div>

    <div class="v-rule"></div>

    <div>
      <div class="sec-head">
        <span class="sec-title">{data["right_title"]}</span>
        <span class="sec-dir">higher is better &uarr;</span>
      </div>
      {"".join(ds_html)}
      <div class="axis axis-ds">{ds_ticks}</div>
      {ds_note_html}
    </div>
  </div>

  <div class="footer">
    <div>{data["footer_left"]}</div>
    <div class="footer-url">huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF</div>
  </div>
</div>
</body>
</html>
"""


def render(data: dict, out_png: Path, html_path: Path) -> None:
    html = _build_html(data)
    html_path.write_text(html, encoding="utf-8")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        CHROME_BIN,
        "--headless=new",
        "--disable-gpu",
        "--hide-scrollbars",
        "--force-device-scale-factor=2",
        "--window-size=1440,810",
        f"--screenshot={out_png}",
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"RENDERED_CLASSIC_BLUE_WHITE: {out_png} ({out_png.stat().st_size:,} B)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-json", default="", help="Optional JSON override; defaults to verified E20 release data")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--html-out", default="/tmp/nagi_release_figure.html")
    args = ap.parse_args()
    data = json.loads(Path(args.data_json).read_text(encoding="utf-8")) if args.data_json else E20_DEFAULT_DATA
    render(data, Path(args.out), Path(args.html_out))


if __name__ == "__main__":
    main()
