"""Render a clean, minimal publication-grade 2x Retina (2880x1620) paired-bar figure via HTML/SVG + Chrome."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

CHROME_BIN = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _build_html(data: dict) -> str:
    rows = data["downstream_rows"]
    kl_rows = data["kl_rows"]

    # Left panel paired horizontal bars (70% .. 100% scale, broken axis indicator)
    lo, hi = 70.0, 100.0
    bar_max_w = 270.0

    def _w_ds(val: float) -> float:
        return max(4.0, (max(lo, min(hi, val)) - lo) / (hi - lo) * bar_max_w)

    ds_grid = "".join(
        f'<line x1="{_w_ds(t):.1f}" y1="0" x2="{_w_ds(t):.1f}" y2="44" stroke="#E9E4DA" stroke-width="1"/>'
        for t in (75, 80, 85, 90, 95, 100)
    )
    ds_html = []
    for r in rows:
        is_avg = bool(r.get("is_summary", False))
        cls = "row row-summary" if is_avg else "row"
        nw = _w_ds(float(r["nagi"]))
        uw = _w_ds(float(r["unsloth"]))
        d_cls = "d-pos" if r["delta_kind"] == "pos" else ("d-neg" if r["delta_kind"] == "neg" else "d-tie")
        svg = (
            f'<svg width="346" height="44" viewBox="0 0 346 44" xmlns="http://www.w3.org/2000/svg">'
            f'{ds_grid}'
            f'<line x1="0.5" y1="0" x2="0.5" y2="44" stroke="#CFC9BC" stroke-width="1"/>'
            f'<rect x="1" y="7" width="{nw:.1f}" height="13" rx="1.5" fill="#C2410C"/>'
            f'<rect x="1" y="24" width="{uw:.1f}" height="13" rx="1.5" fill="#C7C3B8"/>'
            f'<text x="{nw + 8:.1f}" y="17.5" font-family="SF Mono, Menlo, monospace" font-size="12.5" font-weight="700" fill="#18181B">{r["nagi_str"]}</text>'
            f'<text x="{uw + 8:.1f}" y="34.5" font-family="SF Mono, Menlo, monospace" font-size="11.5" fill="#71717A">{r["unsloth_str"]}</text>'
            f'</svg>'
        )
        sub_html = f'<div class="sub">{r["sub"]}</div>' if r.get("sub") else ""
        ds_html.append(
            f'<div class="{cls}">'
            f'  <div class="lbl"><div class="name">{r["name"]}</div>{sub_html}</div>'
            f'  <div class="viz">{svg}</div>'
            f'  <div class="delta {d_cls}">{r["delta_str"]}</div>'
            f'</div>'
        )

    ds_ticks = "".join(
        f'<span style="left:{_w_ds(t):.1f}px">{t}%</span>' for t in (70, 80, 90, 100)
    )

    # Right panel KL bars (true 0.00 .. 0.25 baseline)
    kl_max = 0.25
    kl_max_w = 248.0

    def _w_kl(val: float) -> float:
        return (val / kl_max) * kl_max_w

    kl_grid = "".join(
        f'<line x1="{_w_kl(t):.1f}" y1="0" x2="{_w_kl(t):.1f}" y2="38" stroke="#E9E4DA" stroke-width="1"/>'
        for t in (0.05, 0.10, 0.15, 0.20, 0.25)
    )
    kl_html = []
    for k in kl_rows:
        if k.get("divider_before"):
            kl_html.append('<div class="kl-sep"></div>')
        nw = _w_kl(float(k["nagi"]))
        uw = _w_kl(float(k["unsloth"]))
        is_warn = bool(k.get("is_tradeoff", False))
        bar_col = "#B45309" if is_warn else "#C2410C"
        d_cls = "d-neg" if is_warn else "d-pos"
        svg = (
            f'<svg width="318" height="38" viewBox="0 0 318 38" xmlns="http://www.w3.org/2000/svg">'
            f'{kl_grid}'
            f'<line x1="0.5" y1="0" x2="0.5" y2="38" stroke="#CFC9BC" stroke-width="1"/>'
            f'<rect x="1" y="5" width="{nw:.1f}" height="12" rx="1.5" fill="{bar_col}"/>'
            f'<rect x="1" y="21" width="{uw:.1f}" height="12" rx="1.5" fill="#C7C3B8"/>'
            f'<text x="{nw + 8:.1f}" y="15" font-family="SF Mono, Menlo, monospace" font-size="11.5" font-weight="700" fill="{bar_col}">{k["nagi"]:.3f}</text>'
            f'<text x="{uw + 8:.1f}" y="31" font-family="SF Mono, Menlo, monospace" font-size="11" fill="#71717A">{k["unsloth"]:.3f}</text>'
            f'</svg>'
        )
        kl_html.append(
            f'<div class="kl-row">'
            f'  <div class="kl-lbl">{k["name"]}</div>'
            f'  <div class="viz">{svg}</div>'
            f'  <div class="delta {d_cls}">{k["delta"]}</div>'
            f'</div>'
        )

    kl_ticks = "".join(
        f'<span style="left:{_w_kl(t):.1f}px">{t:.2f}</span>' for t in (0.00, 0.10, 0.20)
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
    background: #FAF8F4;
    color: #18181B;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .page {{
    width: 1440px;
    height: 810px;
    padding: 46px 56px 38px 56px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}

  /* Header */
  .header {{
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    padding-bottom: 18px;
    border-bottom: 1.5px solid #18181B;
  }}
  h1 {{
    font-family: Georgia, "Iowan Old Style", serif;
    font-size: 34px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #141413;
    line-height: 1.1;
  }}
  .meta {{
    margin-top: 8px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 13px;
    color: #52525B;
    font-variant-numeric: tabular-nums;
  }}
  .meta strong {{ color: #18181B; font-weight: 600; }}
  .legend {{
    display: flex;
    gap: 24px;
    align-items: center;
    padding-bottom: 3px;
    font-size: 13.5px;
  }}
  .leg {{ display: flex; align-items: center; gap: 8px; white-space: nowrap; }}
  .sw-n {{ width: 15px; height: 11px; border-radius: 1.5px; background: #C2410C; display: inline-block; }}
  .sw-u {{ width: 15px; height: 11px; border-radius: 1.5px; background: #C7C3B8; display: inline-block; }}
  .leg-n {{ font-weight: 700; color: #18181B; }}
  .leg-u {{ color: #6B7280; }}

  /* Main 2-col body */
  .main {{
    display: grid;
    grid-template-columns: 730px 1px 1fr;
    gap: 44px;
    flex: 1;
    padding: 34px 0 22px 0;
    align-items: start;
  }}
  .v-rule {{ background: #E3DDD2; width: 1px; height: 100%; }}

  .sec-head {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    margin-bottom: 20px;
  }}
  .sec-title {{
    font-size: 15.5px;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: #18181B;
  }}
  .sec-dir {{
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.5px;
    color: #71717A;
  }}

  /* Left rows */
  .row {{
    display: grid;
    grid-template-columns: 230px 356px 124px;
    align-items: center;
    padding: 15px 10px;
    border-bottom: 1px solid #ECE7DD;
  }}
  .row:last-of-type {{ border-bottom: none; }}
  .row-summary {{
    background: #F3EFE7;
    border-top: 1.5px solid #D1CBBF;
    border-bottom: 1.5px solid #D1CBBF;
    border-radius: 2px;
  }}
  .name {{ font-size: 15px; font-weight: 600; color: #18181B; }}
  .row-summary .name {{ font-weight: 700; }}
  .sub {{
    margin-top: 3px;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.2px;
    color: #71717A;
  }}
  .viz {{ display: flex; align-items: center; }}
  .delta {{
    text-align: right;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 13.5px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }}
  .d-pos {{ color: #0F766E; }}
  .d-tie {{ color: #71717A; font-weight: 500; }}
  .d-neg {{ color: #B45309; }}

  .axis {{
    position: relative;
    height: 20px;
    border-top: 1px solid #CFC9BC;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11px;
    color: #8C8A82;
    margin-top: 6px;
  }}
  .axis span {{ position: absolute; top: 5px; transform: translateX(-50%); }}
  .axis-ds {{ margin-left: 240px; width: 270px; }}
  .axis-kl {{ margin-left: 122px; width: 248px; }}

  /* Right rows */
  .kl-row {{
    display: grid;
    grid-template-columns: 122px 322px 66px;
    align-items: center;
    padding: 11px 0;
    border-bottom: 1px solid #ECE7DD;
  }}
  .kl-row:last-of-type {{ border-bottom: none; }}
  .kl-lbl {{ font-size: 14px; font-weight: 600; color: #18181B; }}
  .kl-sep {{
    margin: 8px 0 4px 0;
    border-top: 1px dashed #D1CBBF;
  }}

  /* Minimal footer */
  .footer {{
    border-top: 1px solid #D9D3C7;
    padding-top: 14px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 11.8px;
    color: #6B7280;
  }}
  .footer-url {{ color: #C2410C; font-weight: 600; }}
</style>
</head>
<body>
<div class="page">
  <div class="header">
    <div>
      <h1>{data.get("title", "Muse-Glimmer-1.5-30B-Nagi-IQ2_XXS")}</h1>
      <div class="meta">{data.get("meta_html", "<strong>9.998 GiB</strong> (&minus;4.8 MiB) &middot; 3.083 BPW &middot; Stock llama.cpp &middot; Full 1,064-prompt greedy eval")}</div>
    </div>
    <div class="legend">
      <span class="leg"><span class="sw-n"></span><span class="leg-n">{data.get("legend_nagi", "Nagi IQ2_XXS (9.998 GiB)")}</span></span>
      <span class="leg"><span class="sw-u"></span><span class="leg-u">{data.get("legend_unsloth", "Unsloth UD-IQ2_XXS (10.003 GiB)")}</span></span>
    </div>
  </div>

  <div class="main">
    <div>
      <div class="sec-head">
        <span class="sec-title">{data.get("left_title", "Downstream Accuracy")}</span>
        <span class="sec-dir">higher is better &uarr;</span>
      </div>
      {"".join(ds_html)}
      <div class="axis axis-ds">{ds_ticks}</div>
    </div>

    <div class="v-rule"></div>

    <div>
      <div class="sec-head">
        <span class="sec-title">{data.get("right_title", "Held-Out BF16 Teacher KL (val_64)")}</span>
        <span class="sec-dir">lower is better &darr;</span>
      </div>
      {"".join(kl_html)}
      <div class="axis axis-kl">{kl_ticks}</div>
    </div>
  </div>

  <div class="footer">
    <div>{data.get("footer_left", "56/56 K/V &rarr; Q4_K (0 FFN donors) &middot; CDQuant + LDLQ &middot; verify-logits 3/3 &middot; --jinja reasoning_effort=low")}</div>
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
    print(f"RENDERED_CLEAN_BARS: {out_png} ({out_png.stat().st_size:,} B)")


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
