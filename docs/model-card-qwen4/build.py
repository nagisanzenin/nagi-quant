from pathlib import Path
import json, re, html, zipfile, base64
import markdown
from playwright.sync_api import sync_playwright

root = Path(__file__).resolve().parent
out = root / "build"
assets = out / "assets"
svg = out / "svg"
for p in (assets, svg):
    p.mkdir(parents=True, exist_ok=True)
data = json.loads(
    (
        root.parents[1]
        / "experiments/receipts/qwen4_36of36_n3/full_36of36_master_summary.json"
    ).read_text()
)
keys = [
    "nagi_e27_iq4_xs_v2",
    "nagi_e27_q2_k_xl",
    "unsloth_ud_q2_k_xl",
    "bf16_ref",
    "unsloth_ud_iq4_xs",
    "ista_gsq_rco_iq3_xxs",
    "nagi_e27_iq2_xxs",
    "ista_gsq_rco_iq2_s",
    "unsloth_ud_iq2_xxs",
]
m = [data["models"][key] for key in keys]
for i, shards in json.loads((root / "shards.json").read_text()).items():
    m[int(i)]["total_gib"] = round(sum(shards.values()) / 2**30, 2)
assert len(m) == 9 and keys[6] == "nagi_e27_iq2_xxs"
names = [
    "Nagi IQ4_XS v2",
    "Nagi Q2_K_XL",
    "Unsloth Q2_K_XL",
    "BF16 reference",
    "Unsloth IQ4_XS",
    "ISTA IQ3_XXS",
    "Nagi IQ2_XXS",
    "ISTA IQ2_S",
    "Unsloth IQ2_XXS",
]
ink = "#192444"
mut = "#51607B"
low = "#5146AE"
high = "#086882"
pw = sync_playwright().start()
browser = pw.chromium.launch(
    channel="chrome" if Path("/Applications/Google Chrome.app").exists() else "chromium"
)
page = browser.new_page(device_scale_factor=1)


def start(h):
    global a, H
    H = h
    a = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="{h}" font-family="Arial, sans-serif"><defs><linearGradient id="lo"><stop stop-color="#584EBC"/><stop offset="1" stop-color="#9692E2"/></linearGradient><linearGradient id="hi"><stop stop-color="#55B3C6"/><stop offset="1" stop-color="#107795"/></linearGradient><linearGradient id="mesh" x2="70%" y2="100%"><stop stop-color="#AC9BFF"/><stop offset="1" stop-color="#48DFDA"/></linearGradient></defs>'
    ]
    rect(0, 0, 1600, h, "#FFFFFF")


def rect(x, y, w, h, c, r=0):
    a.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')


def t(x, y, v, s, c=ink, b=0, end=False):
    a.append(
        f'<text x="{x}" y="{y}" font-size="{s}" font-weight="{700 if b else 400}" fill="{c}" text-anchor="{"end" if end else "start"}">{html.escape(str(v))}</text>'
    )


figures = []


def finish(name):
    figures.append(assets / (name + ".png"))
    code = "".join(a) + "</svg>"
    (svg / (name + ".svg")).write_text(code)
    page.set_viewport_size(dict(width=1600, height=H))
    page.set_content("<style>body{margin:0}</style>" + code)
    assert page.evaluate(
        """()=>[...document.querySelectorAll("text")].every(t=>{let b=t.getBBox();return b.x>=0&&b.x+b.width<1601})"""
    ), name
    page.screenshot(path=assets / (name + ".png"))


start(470)
rect(0, 0, 1600, H, "#131F40")
for i in range(54):
    u = i / 53
    a.append(
        f'<path d="M {755+110*u} {540-65*u} C {1050+210*u} {335-440*u}, {1120+180*u} {700-550*u}, 1680 {70-250*u}" stroke="url(#mesh)" stroke-width="3" fill="none" opacity=".94"/>'
    )
for i in range(24):
    a.append(
        f'<path d="M 930 500 Q {1110+i*17} {150+i*14} 1610 {212+9*i}" stroke="#67CDE2" opacity=".25" stroke-width="2" fill="none"/>'
    )
t(64, 85, "NAGI   /   E27", 36, "#8EE1EB", 1)
t(60, 219, "Qwen4-35B-A3B", 108, "white", 1)
t(65, 298, "Mixed-precision GGUFs for llama.cpp", 44, "#DAE4FF")
for x, label, w in [
    (65, "IQ2_XXS", 210),
    (299, "Q2_K_XL", 218),
    (541, "IQ4_XS v2", 238),
]:
    rect(x, 356, w, 65, "#2B3B62", 12)
    t(x + 30, 399, label, 33, "white", 1)
finish("nagi-e27")


def meter(x, y, w, v, cap, lo):
    assert 0 <= v <= cap
    rect(x, y, w, 26, "#E7EBF5", 4)
    rect(x, y, w * v / cap, 26, "url(#lo)" if lo else "url(#hi)", 4)


def score(i, k):
    r = m[i]
    return [
        r["wt2"],
        r["c4"],
        100 * r["ifeval_16k"]["prompt_strict"],
        100 * r["ifeval_16k"]["prompt_loose"],
        100 * r["evalplus_n3"]["overall_plus_pass3"],
        100 * r["evalplus_n3"]["overall_plus_avg3"],
    ][k]


spec = ["WikiText-2", "C4 validation", "Strict", "Loose", "pass@3", "avg@3"]


def fmt(v, k):
    return f"{v:.4f}" if k < 2 else f"{v:.2f}%"


# Keep the tier order identical to the download links below the graphic.
tiers = [
    (6, "IQ2_XXS", "SMALLEST FILES", 12, "#5146AE", "#F1F0FF"),
    (1, "Q2_K_XL", "MID-SIZE", 16, "#375CB0", "#EDF3FF"),
    (0, "IQ4_XS v2", "LOWEST PERPLEXITY", 24, "#086882", "#E7F6F9"),
]
start(1290)
rect(0, 0, 1600, 121, ink)
t(40, 78, "Nagi E27", 56, "white", 1)
t(1556, 75, "Qwen4-35B-A3B    /    Three GGUF builds", 36, "#D5E3FF", 1, True)
for rank, (i, label, role, gpu, col, bg) in enumerate(tiers):
    x = 27 + rank * 521
    rect(x, 155, 504, 436, bg, 14)
    rect(x, 155, 504, 10, col)
    t(x + 25, 221, role, 30, col, 1)
    t(x + 25, 303, label, 61, ink, 1)
    t(x + 25, 378, f"{m[i]['total_gib']:.2f} GiB", 51, col, 1)
    t(x + 477, 376, "on disk", 31, mut, 0, True)
    rect(x + 25, 412, 454, 2, "#CDD7E8")
    t(x + 25, 477, "Core", 36, ink)
    t(x + 477, 477, f"{m[i]['core_gib']:.2f} GiB", 38, ink, 1, True)
    t(x + 25, 549, "GPU target*", 36, ink)
    t(x + 477, 549, f"{gpu} GB", 38, ink, 1, True)
t(
    34,
    652,
    "* With 10.73 GiB of embeddings in system RAM. Context length and runtime buffers affect VRAM use.",
    31,
    mut,
)
for j, (heading, k, cap) in enumerate(
    [
        ("Disk size · GiB ↓", None, 32),
        ("WikiText-2 PPL ↓", 0, 9),
        ("IFEval strict ↑", 2, 100),
        ("EvalPlus pass@3 ↑", 4, 100),
    ]
):
    x = 38 + (j % 2) * 792
    y = 749 + (j // 2) * 249
    t(x, y, heading, 43, ink, 1)
    for h, (i, label, role, gpu, col, bg) in enumerate(tiers):
        z = y + 61 + h * 55
        value = m[i]["total_gib"] if k is None else score(i, k)
        t(x, z, label, 32, col, 1)
        rect(x + 212, z - 24, 350, 24, "#E6EBF4", 4)
        rect(x + 212, z - 24, 350 * value / cap, 24, col, 4)
        t(
            x + 716,
            z,
            fmt(value, k) if k is not None else f"{value:.2f}",
            35,
            ink,
            1,
            True,
        )
rect(0, 1210, 1600, 80, ink)
t(40, 1262, "↓ Lower is better     ↑ Higher is better", 32, "white", 1)
t(1560, 1262, "Scores use each build’s graded cases.", 31, "#D5E3FF", 0, True)
finish("e27-lineup")

for j, (slug, title, foot) in enumerate(
    [
        (
            "perplexity",
            "Perplexity",
            "580 WikiText-2 chunks and 250 C4 chunks. The bars start at 0 and end at 9 and 12, respectively.",
        ),
        (
            "ifeval",
            "IFEval prompt accuracy",
            "n = graded prompts out of 541. The graded subset differs by build. All bars run from 0 to 100%.",
        ),
        (
            "evalplus",
            "EvalPlus Overall+",
            "n = graded problems out of 542. Three attempts per problem were scheduled. All bars run from 0 to 100%.",
        ),
    ]
):
    start(910)
    col = high if j else low
    rect(0, 0, 1600, 108, "#E7F6F9" if j else "#EFEEFF")
    t(36, 72, title, 52, ink, 1)
    t(1560, 69, "↑  HIGHER IS BETTER" if j else "↓  LOWER IS BETTER", 34, col, 1, True)
    t(36, 172, "Build", 32, mut, 1)
    t(535, 172, "n" if j else "GiB¹", 31, mut, 1, True)
    for x, k in [(600, 2 * j), (1110, 2 * j + 1)]:
        t(x, 172, spec[k], 34, col, 1)
    for rank, i in enumerate(
        sorted(range(9), key=lambda i: score(i, 2 * j), reverse=bool(j))
    ):
        y = 241 + rank * 71
        if rank % 2 == 0:
            rect(18, y - 46, 1564, 69, "#F5F7FC", 6)
        t(36, y, names[i], 34, ink, 1)
        t(
            535,
            y,
            [
                f"{m[i]['total_gib']:.2f}",
                m[i]["ifeval_16k"]["n"],
                m[i]["evalplus_n3"]["n_tasks"],
            ][j],
            32,
            mut,
            0,
            True,
        )
        for x, k in [(600, 2 * j), (1110, 2 * j + 1)]:
            v = score(i, k)
            meter(x, y - 26, 293, v, [9, 12, 100, 100, 100, 100][k], not j)
            t(x + 450, y, fmt(v, k), 35, ink, 1, True)
    t(35, 877, ("¹ Total disk. " if not j else "") + foot, 27, mut)
    finish("e27-" + slug)
for i, u, tier in [(6, 8, "IQ2_XXS"), (1, 2, "Q2_K_XL"), (0, 4, "IQ4_XS")]:
    key = keys[i] + "_vs_" + keys[u]
    f = data["paired_ifeval"][key]
    e = data["paired_evalplus_w1"][key]["suites"]["evalplus"]["overall_plus"]
    start(1000)
    rect(0, 0, 1600, 111, ink)
    t(35, 74, tier + (" v2" if i == 0 else ""), 54, "white", 1)
    t(1560, 72, f"≈ {m[i]['total_gib']:.2f} GiB per build", 37, "#D8E4FF", 1, True)
    t(35, 176, "Metric", 32, mut, 1)
    t(416, 176, "Nagi E27", 35, ink, 1)
    t(892, 176, "Unsloth UD", 35, ink, 1)
    t(1550, 176, "p-value", 31, mut, 1, True)
    for k, label in enumerate(
        [
            "WikiText-2 ↓",
            "C4 ↓",
            "IFEval strict ↑",
            "IFEval loose ↑",
            "EP+ pass@3 ↑",
            "EP+ avg@3 ↑",
        ]
    ):
        y = 264 + 109 * k
        if k % 2 == 0:
            rect(16, y - 58, 1568, 95, "#F5F7FC", 8)
        t(35, y, label, 37, low if k < 2 else high, 1)
        if k < 2:
            vals = [score(i, k), score(u, k)]
            p = "—"
        else:
            obj = [f["prompt_strict"], f["prompt_loose"], e["pass_k"], e["avg_k"]][
                k - 2
            ]
            vals = [100 * obj["mean_" + s] for s in "ab"]
            p = f"{obj.get('p_mcnemar',obj.get('p_perm')):.4f}"
        for x, v in zip([416, 892], vals):
            meter(x, y - 27, 248, v, [9, 12, 100, 100, 100, 100][k], k < 2)
            t(x + 405, y, fmt(v, k), 35, ink, 1, True)
        t(1550, y, p, 34, mut, 0, True)
    t(
        38,
        922,
        f"Shared cases   /   {f['n_paired']} IFEval prompts   ·   {e['n_paired_problems']} EvalPlus problems",
        35,
        ink,
        1,
    )
    t(
        38,
        973,
        "↓ Lower is better     ↑ Higher is better     /     McNemar for prompt accuracy and pass@3, permutation test for avg@3.",
        27,
        mut,
    )
    finish("e27-" + tier.lower())
meta, body = (root / "card.md.in").read_text().split("\n---\n", 1)
meta += "\n---\n"
rev = "898ce32f4047ee5e957c2a0e0715dfae39373dee"
git = "https://github.com/nagisanzenin/nagi-quant/"
tables = []
for j, subtitle in enumerate(["Disk (GiB)", "Prompts", "Problems"]):
    lines = [
        f"| Build | {subtitle} | {spec[2*j]} | {spec[2*j+1]} |",
        "|:--|--:|--:|--:|",
    ]
    for i in sorted(range(9), key=lambda i: score(i, 2 * j), reverse=bool(j)):
        n = [
            m[i]["total_gib"],
            m[i]["ifeval_16k"]["n"],
            m[i]["evalplus_n3"]["n_tasks"],
        ][j]
        lines.append(
            f"| {names[i]} | {n} | {fmt(score(i,2*j),2*j)} | {fmt(score(i,2*j+1),2*j+1)} |"
        )
    tables.append("\n".join(lines))
text = (
    body.replace("{{TABLES}}", "\n\n".join(tables))
    .replace("{{REV}}", git + "blob/" + rev)
    .replace("{{TREE}}", git + "tree/" + rev)
)
# Keep research, citation and related-model links visible above the first section.
assert "## Choose your build" in text and "(assets/e27-lineup.png)" in text
intro = text.split("## Choose your build", 1)[0]
for url in (
    "https://github.com/nagisanzenin/nagi-quant",
    "https://github.com/nagisanzenin/nagi-quant/blob/main/paper/nagi_act_moe_paper.pdf",
    "https://doi.org/10.5281/zenodo.25834593",
    "https://github.com/nagisanzenin/nagi-quant/blob/main/experiments/INDEX.md",
    "https://github.com/nagisanzenin/nagi-quant/tree/main/formal",
    "https://initlabs.si/",
    "https://doi.org/10.5281/zenodo.25729028",
    "https://nagisanzenin.github.io/research/nagi-quant/",
    "https://github.com/nagisanzenin/nagi-quant/blob/main/paper/vcq_virtual_constant_paper.pdf",
    "https://nagisanzenin.github.io/research/nagi-quant/citation.bib",
    "https://huggingface.co/collections/nagisanzeninz/nagi-quant-flagship-stock-gguf-releases-6b35f795faf1e40e5735d8b0",
    "https://huggingface.co/nagisanzeninz/Muse-Glimmer-1.5-30B-Nagi-GGUF",
):
    assert f"]({url})" in intro, f"Missing model-card header link: {url}"

assert "{{TABLES}}" not in text and text.count("```") % 2 == 0
(out / "README.md").write_text(meta + text)
htmlbody = markdown.markdown(
    text.replace("<details>", '<details markdown="1">'),
    extensions=["md_in_html", "tables", "fenced_code", "toc"],
)
assert set(re.findall('src="assets/([^"]+)"', htmlbody)) == {p.name for p in figures}
assert all(
    f'id="{frag}"' in htmlbody for frag in re.findall('href="#([^"]+)"', htmlbody)
)
for pic in figures:
    htmlbody = htmlbody.replace(
        'src="assets/' + pic.name + '"',
        'src="data:image/png;base64,'
        + base64.b64encode(pic.read_bytes()).decode()
        + '"',
    )
css = """*{box-sizing:border-box}body{margin:0;background:#fff;color:#192444;font:16px/1.58 -apple-system,BlinkMacSystemFont,Arial,sans-serif}main{max-width:960px;margin:auto;padding:20px 22px 70px}h2{font-size:1.55rem;border-bottom:1px solid #dde3ef;padding-bottom:8px;margin-top:36px}h3{margin-top:30px}a{color:#4641AE;text-decoration:none}a:hover{text-decoration:underline}img{width:100%;height:auto;display:block}p,li{overflow-wrap:anywhere}li{margin:.55em 0}table{width:100%;border-collapse:collapse;font-size:15px;font-variant-numeric:tabular-nums}td,th{padding:10px;border-bottom:1px solid #e1e7f2}th{background:#f0f2fa}code{font-size:.87em;background:#f2f4fa;border-radius:5px;padding:2px 4px}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f6fb;color:#25335b;padding:18px;border-radius:10px}pre code{padding:0}details{overflow-wrap:anywhere;padding:12px 14px;background:#fafbfe;border:1px solid #e1e7ef;border-radius:9px}summary{cursor:pointer;font-weight:600} @media(max-width:600px){main{padding:8px 13px}body{font-size:15px}td,th{font-size:12px;padding:6px 3px;overflow-wrap:anywhere}details{padding:6px}pre{padding:9px}}"""
preview = (
    '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen4-35B-A3B · Nagi E27</title><style>'
    + css
    + "</style><main>"
    + htmlbody
    + "</main></html>"
)
(out / "Preview.html").write_text(preview)
page.goto((out / "Preview.html").as_uri())
for width in [390, 940]:
    page.set_viewport_size(dict(width=width, height=1200))
    for state in [False, True]:
        page.evaluate(
            '(s)=>document.querySelectorAll("details").forEach(d=>d.open=s)', state
        )
        assert page.evaluate(
            "document.documentElement.scrollWidth<=innerWidth && [...document.images].every(i=>i.naturalWidth===1600)"
        )
        if not state:
            page.screenshot(path=out / f"preview-{width}.png")
with zipfile.ZipFile(out / "HF-card.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in [out / "README.md", *sorted(figures)]:
        z.write(f, f.relative_to(out))
browser.close()
pw.stop()
