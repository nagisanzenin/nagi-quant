"""Render a clean, classic Blue & White publication-grade 2x Retina (2880x1620) benchmark figure via HTML/SVG + Chrome."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _build_html(data: dict) -> str:
    kpis = data["kpis"]
    rows = data["downstream_rows"]
    kl_rows = data["kl_rows"]
    tail_pills = data.get("tail_pills", [])

    # KPI strip
    kpi_html = []
    for k in kpis:
        kpi_html.append(
            f'<div class="kpi">'
            f'  <div class="kpi-lbl">{k["label"]}</div>'
            f'  <div class="kpi-val">{k["value"]}</div>'
            f'  <div class="kpi-sub">{k["sub"]}</div>'
            f'</div>'
        )

    # Left panel paired horizontal bars (80% .. 100% scale, crisp broken-axis clarity)
    lo, hi = 80.0, 100.0
    bar_max_w = 278.0

    def _w_ds(val: float) -> float:
        return max(6.0, (max(lo, min(hi, val)) - lo) / (hi - lo) * bar_max_w)

    ds_grid = "".join(
        f'<line x1="{_w_ds(t):.1f}" y1="0" x2="{_w_ds(t):.1f}" y2="42" stroke="#E2E8F0" stroke-width="1"/>'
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
                f'<line x1="{bx:.1f}" y1="2" x2="{bx:.1f}" y2="40" '
                f'stroke="#0F4C81" stroke-width="1.25" stroke-dasharray="3,2.5" opacity="0.72"/>'
            )
        bar_fill = "#1D4ED8" if not is_avg else "#0F3D91"
        svg = (
            f'<svg width="356" height="42" viewBox="0 0 356 42" xmlns="http://www.w3.org/2000/svg">'
            f'{ds_grid}'
            f'<line x1="0.5" y1="0" x2="0.5" y2="42" stroke="#94A3B8" stroke-width="1"/>'
            f'<rect x="1" y="6" width="{nw:.1f}" height="13" rx="2" fill="{bar_fill}"/>'
            f'<rect x="1" y="23" width="{uw:.1f}" height="13" rx="2" fill="#CBD5E1"/>'
            f'{bf16_line}'
            f'<text x="{nw + 8:.1f}" y="16.5" font-family="SF Mono, Menlo, monospace" font-size="12.5" font-weight="700" fill="#0B2545">{r["nagi_str"]}</text>'
            f'<text x="{uw + 8:.1f}" y="33.5" font-family="SF Mono, Menlo, monospace" font-size="11.5" fill="#64748B">{r["unsloth_str"]}</text>'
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

    # Right panel KL bars (true 0.00 .. 0.30 baseline)
    kl_max = 0.30
    kl_max_w = 242.0

    def _w_kl(val: float) -> float:
        return min(kl_max_w, (val / kl_max) * kl_max_w)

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
        bar_col = "#0F3D91" if is_sum else "#1D4ED8"
        svg = (
            f'<svg width="308" height="34" viewBox="0 0 308 34" xmlns="http://www.w3.org/2000/svg">'
            f'{kl_grid}'
            f'<line x1="0.5" y1="0" x2="0.5" y2="34" stroke="#94A3B8" stroke-width="1"/>'
            f'<rect x="1" y="4" width="{nw:.1f}" height="11" rx="2" fill="{bar_col}"/>'
            f'<rect x="1" y="19" width="{uw:.1f}" height="11" rx="2" fill="#CBD5E1"/>'
            f'<text x="{nw + 7:.1f}" y="13.2" font-family="SF Mono, Menlo, monospace" font-size="11.5" font-weight="700" fill="{bar_col}">{k["nagi"]:.3f}</text>'
            f'<text x="{uw + 7:.1f}" y="28.2" font-family="SF Mono, Menlo, monospace" font-size="10.8" fill="#64748B">{k["unsloth"]:.3f}</text>'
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
  }}
  .top-bar {{
    width: 1440px;
    height: 5px;
    background: linear-gradient(90deg, #0B2545 0%, #1D4ED8 55%, #3B82F6 100%);
  }}
  .page {{
    width: 1440px;
    height: 805px;
    padding: 28px 48px 24px 48px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}

  /* Header */
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 14px;
    border-bottom: 1.5px solid #CBD5E1;
  }}
  .eyebrow {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #1D4ED8;
    margin-bottom: 4px;
  }}
  h1 {{
    font-size: 30px;
    font-weight: 800;
    letter-spacing: -0.025em;
    color: #0B2545;
    line-height: 1.1;
  }}
  .meta {{
    margin-top: 6px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 12.2px;
    color: #475569;
    font-variant-numeric: tabular-nums;
  }}
  .meta strong {{ color: #0B2545; font-weight: 700; }}
  .legend {{
    display: flex;
    gap: 20px;
    align-items: center;
    padding: 8px 14px;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-radius: 6px;
    font-size: 12.8px;
  }}
  .leg {{ display: flex; align-items: center; gap: 8px; white-space: nowrap; }}
  .sw-n {{ width: 14px; height: 10px; border-radius: 2px; background: #1D4ED8; display: inline-block; }}
  .sw-u {{ width: 14px; height: 10px; border-radius: 2px; background: #CBD5E1; display: inline-block; }}
  .sw-b {{ width: 14px; height: 0; border-top: 2px dashed #0F4C81; display: inline-block; }}
  .leg-n {{ font-weight: 700; color: #0B2545; }}
  .leg-u {{ color: #475569; font-weight: 500; }}

  /* KPI Strip */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 16px;
    margin-top: 16px;
  }}
  .kpi {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #1D4ED8;
    border-radius: 6px;
    padding: 12px 16px;
  }}
  .kpi-lbl {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #475569;
  }}
  .kpi-val {{
    margin-top: 4px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 24px;
    font-weight: 800;
    color: #0B2545;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
  }}
  .kpi-sub {{
    margin-top: 3px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.2px;
    color: #1D4ED8;
    font-weight: 600;
  }}

  /* Main 2-col body */
  .main {{
    display: grid;
    grid-template-columns: 708px 1px 1fr;
    gap: 32px;
    flex: 1;
    padding: 18px 0 12px 0;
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
    font-size: 14.8px;
    font-weight: 800;
    letter-spacing: -0.01em;
    color: #0B2545;
  }}
  .sec-dir {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 600;
    color: #1D4ED8;
    background: #EFF6FF;
    padding: 2px 8px;
    border-radius: 99px;
    border: 1px solid #DBEAFE;
  }}

  /* Left rows */
  .row {{
    display: grid;
    grid-template-columns: 238px 362px 96px;
    align-items: center;
    padding: 9px 10px;
    border-bottom: 1px solid #F1F5F9;
  }}
  .row:last-of-type {{ border-bottom: none; }}
  .row-summary {{
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    border-radius: 5px;
    margin-bottom: 4px;
  }}
  .name {{ font-size: 13.8px; font-weight: 700; color: #0F172A; }}
  .row-summary .name {{ color: #0B2545; font-weight: 800; }}
  .sub {{
    margin-top: 2px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.6px;
    color: #64748B;
  }}
  .viz {{ display: flex; align-items: center; }}
  .delta-wrap {{ text-align: right; }}
  .delta {{
    display: inline-block;
    padding: 3px 8px;
    border-radius: 4px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 12px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }}
  .d-pos {{ color: #1D4ED8; background: #EFF6FF; border: 1px solid #BFDBFE; }}
  .d-tie {{ color: #475569; background: #F1F5F9; border: 1px solid #E2E8F0; }}
  .d-neg {{ color: #64748B; background: #F8FAFC; border: 1px solid #E2E8F0; }}

  .axis {{
    position: relative;
    height: 18px;
    border-top: 1px solid #CBD5E1;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.5px;
    color: #64748B;
    margin-top: 4px;
  }}
  .axis span {{ position: absolute; top: 4px; transform: translateX(-50%); }}
  .axis-ds {{ margin-left: 248px; width: 278px; }}
  .axis-kl {{ margin-left: 162px; width: 242px; }}

  /* Right rows */
  .kl-row {{
    display: grid;
    grid-template-columns: 156px 312px 76px;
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
  .kl-lbl {{ font-size: 13px; font-weight: 700; color: #0F172A; }}
  .kl-summary .kl-lbl {{ color: #0B2545; font-weight: 800; }}

  .tail-strip {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-top: 12px;
  }}
  .tail-pill {{
    background: #F8FAFC;
    border: 1px solid #DBEAFE;
    border-radius: 5px;
    padding: 7px 10px;
    display: flex;
    flex-direction: column;
    gap: 2px;
  }}
  .tp-k {{ font-size: 10.2px; font-weight: 700; color: #475569; text-transform: uppercase; letter-spacing: 0.04em; }}
  .tp-v {{ font-family: "SF Mono", Menlo, monospace; font-size: 12.2px; font-weight: 700; color: #0B2545; }}
  .tp-d {{ font-family: "SF Mono", Menlo, monospace; font-size: 11px; font-weight: 700; color: #1D4ED8; }}

  /* Minimal footer */
  .footer {{
    border-top: 1px solid #CBD5E1;
    padding-top: 10px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    color: #475569;
  }}
  .footer-url {{ color: #1D4ED8; font-weight: 700; white-space: nowrap; margin-left: 18px; }}
</style>
</head>
<body>
<div class="top-bar"></div>
<div class="page">
  <div class="header">
    <div>
      <div class="eyebrow">{data.get("eyebrow", "Nagi-CDQ E19 · Stock llama.cpp Sub-10 GiB 2-Bit Pareto Frontier")}</div>
      <h1>{data.get("title", "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS")}</h1>
      <div class="meta">{data.get("meta_html", "")}</div>
    </div>
    <div class="legend">
      <span class="leg"><span class="sw-n"></span><span class="leg-n">{data.get("legend_nagi", "Nagi E19 (9.998 GiB)")}</span></span>
      <span class="leg"><span class="sw-u"></span><span class="leg-u">{data.get("legend_unsloth", "Unsloth UD-IQ2_XXS (10.003 GiB)")}</span></span>
      <span class="leg"><span class="sw-b"></span><span class="leg-u">BF16 Ref (51.9 GiB)</span></span>
    </div>
  </div>

  <div class="kpi-grid">{"".join(kpi_html)}</div>

  <div class="main">
    <div>
      <div class="sec-head">
        <span class="sec-title">{data.get("left_title", "Gold-Standard n=3 Accuracy (T=0.6, max_tok=8192)")}</span>
        <span class="sec-dir">higher is better &uarr;</span>
      </div>
      {"".join(ds_html)}
      <div class="axis axis-ds">{ds_ticks}</div>
    </div>

    <div class="v-rule"></div>

    <div>
      <div class="sec-head">
        <span class="sec-title">{data.get("right_title", "Held-Out BF16 Teacher KL (val_128, Zero-Leak)")}</span>
        <span class="sec-dir">lower is better &darr;</span>
      </div>
      {"".join(kl_html)}
      <div class="axis axis-kl">{kl_ticks}</div>
      {pills_html}
    </div>
  </div>

  <div class="footer">
    <div>{data.get("footer_left", "")}</div>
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
    ap.add_argument("--data-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--html-out", default="/tmp/nagi_release_figure.html")
    args = ap.parse_args()
    data = json.loads(Path(args.data_json).read_text(encoding="utf-8"))
    render(data, Path(args.out), Path(args.html_out))


if __name__ == "__main__":
    main()
