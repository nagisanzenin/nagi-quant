# Qwen4-35B-A3B · Nagi E27 model card

[Published model](https://huggingface.co/nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF) · [Reviewed HF revision](https://huggingface.co/nagisanzeninz/Qwen4-35B-A3B-Nagi-GGUF/commit/98d3d2f59cdee7ebb9d94a08fa846d6bf80e13af)

The local builder renders the cover, build selector, three nine-build comparisons and three paired comparisons. It does not download weights or publish changes.

## Rebuild

From the repository root, use Python 3.12 and Google Chrome on macOS or Playwright Chromium on other platforms.

```sh
cd docs/model-card-qwen4
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# Where Chrome for macOS is unavailable
.venv/bin/python -m playwright install chromium
.venv/bin/python build.py
```

Open `build/Preview.html` for the offline preview. The build checks local image references, section links and viewport overflow at 390 and 940 px with details open and closed. The publishable files in `build/HF-card.zip` are the generated README and eight PNGs. Editable vector files are in `build/svg/`.

## Inputs and verification

- Edit `card.md.in` for prose and metadata. Review the narrative, cohort sizes and citations whenever the benchmark snapshot changes.
- The figures and score tables read the [36-result summary](../../experiments/receipts/qwen4_36of36_n3/full_36of36_master_summary.json). The overview uses each build's graded subset. The three tier charts use common cases for IFEval and EvalPlus. The earlier IQ2-only CSV is retained for reference and is no longer a build input.
- `shards.json` records sizes in bytes from the Nagi, Unsloth and ISTA Hub file inventories, in the build order defined by `keys` in `build.py`. Sum the shards before rounding to GiB. Optional projectors and drafters are excluded.
- Run `(cd build && shasum -a 256 -c ../reference.sha256)` to compare the README, SVGs and PNGs with the reviewed build. Browser and font differences may change raster output.
