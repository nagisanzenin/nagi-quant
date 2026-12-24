"""Render a publication-grade 2x Retina (2880x1620) scientific figure via HTML/SVG + headless Chrome."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _build_html(data: dict) -> str:
    # Unpack paired downstream metrics
    rows = data["downstream_rows"]
    kl_rows = data["kl_rows"]
    subtitle_right = data["subtitle_right"]
    footnote_left = data["footnote_left"]
    hero_badge = data["hero_badge"]

    # Build left-column table + inline SVG dumbbell rows (scale 70..100%)
    def _x_pct(val: float, lo: float = 70.0, hi: float = 100.0, w: float = 176.0, pad: float = 10.0) -> float:
        clamped = max(lo, min(hi, val))
        return pad + (clamped - lo) / (hi - lo) * (w - 2 * pad)

    ds_html_parts = []
    for r in rows:
        is_avg = r.get("is_summary", False)
        row_cls = "ds-row ds-row-summary" if is_avg else "ds-row"
        u_val = float(r["unsloth"])
        n_val = float(r["nagi"])
        ux = _x_pct(u_val)
        nx = _x_pct(n_val)
        x1, x2 = (ux, nx) if ux <= nx else (nx, ux)
        line_col = "#0F766E" if n_val > u_val else ("#C2410C" if n_val < u_val else "#A1A1AA")
        delta_cls = "delta-pos" if r["delta_kind"] == "pos" else ("delta-neg" if r["delta_kind"] == "neg" else "delta-tie")

        # Tick lines at 75, 80, 85, 90, 95, 100
        ticks = "".join(
            f'<line x1="{_x_pct(t):.1f}" y1="4" x2="{_x_pct(t):.1f}" y2="28" stroke="#EAE6DD" stroke-width="1"/>'
            for t in (75, 80, 85, 90, 95, 100)
        )
        # Concentric ring when exact tie so both dots remain clearly legible!
        if abs(u_val - n_val) < 1e-6:
            dots_svg = (
                f'<circle cx="{ux:.1f}" cy="16" r="6.4" fill="#FFFFFF" stroke="#71717A" stroke-width="1.8"/>'
                f'<circle cx="{nx:.1f}" cy="16" r="3.6" fill="#C2410C"/>'
            )
        else:
            dots_svg = (
                f'<circle cx="{ux:.1f}" cy="16" r="4.8" fill="#FFFFFF" stroke="#71717A" stroke-width="2.0"/>'
                f'<circle cx="{nx:.1f}" cy="16" r="5.2" fill="#C2410C"/>'
            )
        svg = (
            f'<svg width="176" height="32" viewBox="0 0 176 32" xmlns="http://www.w3.org/2000/svg">'
            f'{ticks}'
            f'<line x1="10" y1="16" x2="166" y2="16" stroke="#E5E0D5" stroke-width="1.2"/>'
            f'<line x1="{x1:.1f}" y1="16" x2="{x2:.1f}" y2="16" stroke="{line_col}" stroke-width="2.6" stroke-linecap="round"/>'
            f'{dots_svg}'
            f'</svg>'
        )
        ds_html_parts.append(
            f'<div class="{row_cls}">'
            f'  <div class="ds-label">'
            f'    <div class="ds-name">{r["name"]}</div>'
            f'    <div class="ds-sub">{r["sub"]}</div>'
            f'  </div>'
            f'  <div class="ds-viz">{svg}</div>'
            f'  <div class="ds-num ds-u">{r["unsloth_str"]}</div>'
            f'  <div class="ds-num ds-n">{r["nagi_str"]}</div>'
            f'  <div class="ds-delta"><span class="pill {delta_cls}">{r["delta_str"]}</span></div>'
            f'</div>'
        )

    # Right-column KL bars (true 0.00 to 0.26 baseline!)
    kl_max = 0.26
    kl_w = 246.0
    kl_html_parts = []
    for idx, k in enumerate(kl_rows):
        if k.get("divider_before"):
            kl_html_parts.append('<div class="kl-divider"><span>Plain-text OOD trade-off (documented)</span></div>')
        u_w = (float(k["unsloth"]) / kl_max) * kl_w
        n_w = (float(k["nagi"]) / kl_max) * kl_w
        is_warn = bool(k.get("is_tradeoff", False))
        bar_col = "#B45309" if is_warn else "#C2410C"
        delta_col = "kl-delta-warn" if is_warn else "kl-delta-win"
        grid_lines = "".join(
            f'<line x1="{(t / kl_max) * kl_w:.1f}" y1="0" x2="{(t / kl_max) * kl_w:.1f}" y2="30" stroke="#EFECE4" stroke-width="1"/>'
            for t in (0.05, 0.10, 0.15, 0.20, 0.25)
        )
        svg_kl = (
            f'<svg width="318" height="30" viewBox="0 0 318 30" xmlns="http://www.w3.org/2000/svg">'
            f'{grid_lines}'
            f'<line x1="0.5" y1="0" x2="0.5" y2="30" stroke="#D4CEC2" stroke-width="1"/>'
            f'<rect x="1" y="4" width="{n_w:.1f}" height="9" rx="1.5" fill="{bar_col}"/>'
            f'<rect x="1" y="16" width="{u_w:.1f}" height="9" rx="1.5" fill="#C4C1B8"/>'
            f'<text x="{n_w + 7:.1f}" y="11.5" font-family="SF Mono, Menlo, monospace" font-size="10.5" font-weight="600" fill="{bar_col}">{k["nagi"]:.4f}</text>'
            f'<text x="{u_w + 7:.1f}" y="23.5" font-family="SF Mono, Menlo, monospace" font-size="10.0" fill="#71717A">{k["unsloth"]:.4f}</text>'
            f'</svg>'
        )
        kl_html_parts.append(
            f'<div class="kl-row">'
            f'  <div class="kl-label">'
            f'    <div class="kl-name">{k["name"]}</div>'
            f'    <div class="kl-sub">{k["sub"]}</div>'
            f'  </div>'
            f'  <div class="kl-viz">{svg_kl}</div>'
            f'  <div class="kl-delta {delta_col}">{k["delta"]}</div>'
            f'</div>'
        )

    axis_ticks_ds = "".join(
        f'<span style="left:{_x_pct(t):.1f}px">{t}%</span>' for t in (70, 80, 90, 100)
    )
    axis_ticks_kl = "".join(
        f'<span style="left:{(t / kl_max) * kl_w:.1f}px">{t:.2f}</span>' for t in (0.00, 0.10, 0.20)
    )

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
    background: #F9F7F2;
    color: #18181B;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .page {{
    width: 1440px;
    height: 810px;
    padding: 34px 48px 28px 48px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  /* Header */
  .header {{
    border-bottom: 1.5px solid #18181B;
    padding-bottom: 16px;
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
  }}
  .eyebrow {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.09em;
    color: #C2410C;
    text-transform: uppercase;
    margin-bottom: 6px;
  }}
  h1 {{
    font-family: Georgia, "Iowan Old Style", "Times New Roman", serif;
    font-size: 31px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #141413;
    line-height: 1.12;
  }}
  .subtitle {{
    margin-top: 6px;
    font-size: 13.5px;
    color: #52525B;
    font-weight: 400;
  }}
  .subtitle strong {{ color: #18181B; font-weight: 600; }}
  .header-right {{
    text-align: right;
    display: flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 7px;
  }}
  .hero-badge {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 12px;
    font-weight: 600;
    color: #0F766E;
    background: #E6F4F1;
    border: 1px solid #B5DFD7;
    padding: 4px 10px;
    border-radius: 3px;
    letter-spacing: 0.01em;
  }}
  .spec-strip {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.5px;
    color: #52525B;
    font-variant-numeric: tabular-nums;
  }}

  /* Main two-column scientific body */
  .main {{
    display: grid;
    grid-template-columns: 790px 1px 1fr;
    gap: 28px;
    flex: 1;
    padding: 20px 0 14px 0;
    align-items: stretch;
  }}
  .v-rule {{ background: #E3DED4; width: 1px; height: 100%; }}

  .col-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 10px;
  }}
  .col-title {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.07em;
    color: #18181B;
    text-transform: uppercase;
  }}
  .col-note {{
    font-size: 11.5px;
    color: #71717A;
  }}
  .legend {{
    display: flex;
    gap: 22px;
    align-items: center;
    margin-bottom: 12px;
    padding: 7px 12px;
    background: #FFFFFF;
    border: 1px solid #E5E0D5;
    border-radius: 3px;
    font-size: 12px;
  }}
  .leg-item {{ display: flex; align-items: center; gap: 7px; }}
  .dot-n {{ width: 10px; height: 10px; border-radius: 50%; background: #C2410C; display: inline-block; }}
  .dot-u {{ width: 10px; height: 10px; border-radius: 50%; background: #FFFFFF; border: 2px solid #71717A; display: inline-block; }}
  .bar-n {{ width: 14px; height: 8px; border-radius: 1.5px; background: #C2410C; display: inline-block; }}
  .bar-u {{ width: 14px; height: 8px; border-radius: 1.5px; background: #C4C1B8; display: inline-block; }}
  .leg-n {{ font-weight: 600; color: #18181B; }}
  .leg-u {{ color: #52525B; }}

  /* Left table + dumbbell */
  .ds-table-head {{
    display: grid;
    grid-template-columns: 274px 184px 86px 86px 140px;
    align-items: center;
    padding: 0 10px 6px 10px;
    border-bottom: 1px solid #D4CEC2;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.5px;
    font-weight: 600;
    color: #71717A;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .ds-table-head .num-h {{ text-align: right; }}
  .ds-table-head .del-h {{ text-align: right; }}
  .ds-axis {{
    position: relative;
    height: 14px;
    width: 176px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 9.5px;
    color: #8C8A82;
  }}
  .ds-axis span {{ position: absolute; transform: translateX(-50%); }}

  .ds-body {{
    background: #FFFFFF;
    border: 1px solid #E5E0D5;
    border-top: none;
    border-radius: 0 0 3px 3px;
  }}
  .ds-row {{
    display: grid;
    grid-template-columns: 274px 184px 86px 86px 140px;
    align-items: center;
    padding: 15px 10px;
    border-bottom: 1px solid #EFECE4;
  }}
  .ds-row:last-child {{ border-bottom: none; }}
  .ds-row-summary {{
    background: #FDFBF7;
    border-top: 1.5px solid #D4CEC2;
    border-bottom: 1.5px solid #D4CEC2;
  }}
  .ds-name {{ font-size: 13.5px; font-weight: 600; color: #18181B; }}
  .ds-sub {{ font-size: 11px; color: #71717A; margin-top: 2px; font-family: "SF Mono", Menlo, monospace; }}
  .ds-viz {{ display: flex; align-items: center; }}
  .ds-num {{
    text-align: right;
    font-family: "SF Mono", Menlo, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 13.5px;
  }}
  .ds-u {{ color: #6B7280; }}
  .ds-n {{ color: #141413; font-weight: 700; }}
  .ds-delta {{ text-align: right; }}
  .pill {{
    display: inline-block;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    font-weight: 600;
    padding: 3px 8px;
    border-radius: 3px;
    font-variant-numeric: tabular-nums;
  }}
  .delta-pos {{ background: #E6F4F1; color: #0F766E; border: 1px solid #B5DFD7; }}
  .delta-tie {{ background: #F4F3EF; color: #52525B; border: 1px solid #E2DFD7; }}
  .delta-neg {{ background: #FEF3E2; color: #B45309; border: 1px solid #F3D4A2; }}

  .footnote {{
    margin-top: 10px;
    font-size: 11px;
    color: #71717A;
    line-height: 1.4;
  }}

  /* Right KL panel */
  .kl-card {{
    background: #FFFFFF;
    border: 1px solid #E5E0D5;
    border-radius: 3px;
    padding: 12px 14px 10px 14px;
  }}
  .kl-row {{
    display: grid;
    grid-template-columns: 112px 320px 66px;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid #F2EFE8;
  }}
  .kl-row:last-of-type {{ border-bottom: none; }}
  .kl-name {{ font-size: 12.5px; font-weight: 600; color: #18181B; }}
  .kl-sub {{ font-size: 10px; color: #8C8A82; font-family: "SF Mono", Menlo, monospace; margin-top: 1px; }}
  .kl-viz {{ display: flex; align-items: center; }}
  .kl-delta {{
    text-align: right;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 12px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }}
  .kl-delta-win {{ color: #0F766E; }}
  .kl-delta-warn {{ color: #B45309; }}
  .kl-divider {{
    margin: 6px 0 4px 0;
    border-top: 1px dashed #D9D3C7;
    padding-top: 5px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 9.8px;
    color: #9A7B4F;
    text-transform: uppercase;
    letter-spacing: 0.05em;
  }}
  .kl-axis-wrap {{
    margin-left: 112px;
    margin-top: 6px;
    position: relative;
    height: 15px;
    width: 246px;
    border-top: 1px solid #D4CEC2;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 9.5px;
    color: #8C8A82;
  }}
  .kl-axis-wrap span {{ position: absolute; top: 3px; transform: translateX(-50%); }}

  /* Footer provenance bar */
  .footer {{
    border-top: 1px solid #D4CEC2;
    background: #F2EFE8;
    padding: 12px 16px;
    border-radius: 3px;
    display: grid;
    grid-template-columns: 1fr auto;
    gap: 20px;
    align-items: center;
  }}
  .method-line {{
    font-size: 11.5px;
    color: #3F3F46;
    line-height: 1.45;
  }}
  .method-line strong {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.5px;
    color: #18181B;
    letter-spacing: 0.04em;
    margin-right: 4px;
  }}
  .cmd-box {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.8px;
    background: #FFFFFF;
    border: 1px solid #DDD8CC;
    border-radius: 3px;
    padding: 8px 12px;
    color: #18181B;
    line-height: 1.5;
    text-align: left;
  }}
  .cmd-url {{ color: #C2410C; font-weight: 600; }}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div>
      <div class="eyebrow">Figure 1 &middot; Sub-10 GiB Quantization Benchmark &middot; Unmodified Stock llama.cpp</div>
      <h1>Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS</h1>
      <div class="subtitle">Paired greedy head-to-head vs <strong>Unsloth UD-IQ2_XXS</strong> &middot; <code>--jinja</code> <code>reasoning_effort=low</code> &middot; <strong>0</strong> GGUF format changes</div>
    </div>
    <div class="header-right">
      <div class="hero-badge">{hero_badge}</div>
      <div class="spec-strip">{subtitle_right}</div>
    </div>
  </div>

  <div class="main">
    <!-- Left Column: Paired Downstream -->
    <div class="col-left">
      <div class="col-head">
        <span class="col-title">A. Paired Downstream Benchmarks</span>
        <span class="col-note">Greedy temp=0.0, top_k=1 &middot; Higher is better &uarr;</span>
      </div>
      <div class="legend">
        <span class="leg-item"><span class="dot-n"></span><span class="leg-n">Nagi IQ2_XXS (9.9983 GiB)</span></span>
        <span class="leg-item"><span class="dot-u"></span><span class="leg-u">Unsloth UD-IQ2_XXS (10.0029 GiB)</span></span>
        <span style="margin-left:auto;font-family:'SF Mono',Menlo,monospace;font-size:10.5px;color:#0F766E;font-weight:600;">-4.79 MiB smaller</span>
      </div>
      <div class="ds-table-head">
        <div>Benchmark</div>
        <div class="ds-axis">{axis_ticks_ds}</div>
        <div class="num-h">Unsloth</div>
        <div class="num-h">Nagi</div>
        <div class="del-h">Paired Delta</div>
      </div>
      <div class="ds-body">
        {"".join(ds_html_parts)}
      </div>
      <div class="footnote">{footnote_left}</div>
    </div>

    <div class="v-rule"></div>

    <!-- Right Column: Held-Out KL -->
    <div class="col-right">
      <div class="col-head">
        <span class="col-title">B. Held-Out BF16 Teacher KL (val_64)</span>
        <span class="col-note">65,536 tok &middot; Lower is better &darr;</span>
      </div>
      <div class="legend">
        <span class="leg-item"><span class="bar-n"></span><span class="leg-n">Nagi IQ2_XXS</span></span>
        <span class="leg-item"><span class="bar-u"></span><span class="leg-u">Unsloth UD-IQ2_XXS</span></span>
        <span style="margin-left:auto;font-family:'SF Mono',Menlo,monospace;font-size:10.5px;color:#0F766E;font-weight:600;">12/12 Harmony wins</span>
      </div>
      <div class="kl-card">
        {"".join(kl_html_parts)}
        <div class="kl-axis-wrap">{axis_ticks_kl}</div>
      </div>
      <div class="footnote">Held-out 4-domain evaluation (FineWeb-Edu + native Harmony Code, Math, Science, and 1,550 special control tokens). Nagi cuts KL across all 4 Harmony channels and overall KL (&minus;12.98%), with an EIV attenuation trade-off on plain-text FineWeb (+10.60%).</div>
    </div>
  </div>

  <div class="footer">
    <div class="method-line">
      <div><strong>METHOD:</strong> 56/56 sub-4-bit K/V &rarr; Q4_K (0 FFN donors; funded by 27 Q4_K &rarr; IQ4_XS) &middot; Inversion-free CDQuant + Full-Tuple LDLQ (413/417 wins, &minus;38.34% LM-head MSE).</div>
      <div><strong>CALIBRATION &amp; VERIFY:</strong> 524K zero-contamination tokens (FineWeb-Edu + STEM/code + greedy Harmony) &middot; verify-logits 3/3 exact vs stock llama-server &middot; 0.000% loops (MMLU+JSON).</div>
    </div>
    <div class="cmd-box">
      <div class="cmd-url">huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF</div>
      <div>llama-server -hf nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF:IQ2_XXS -ngl 99 -fa on --jinja</div>
    </div>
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
    print(f"RENDERED_2X_RETINA: {out_png} ({out_png.stat().st_size:,} B)")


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
