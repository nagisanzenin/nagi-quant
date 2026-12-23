# Scientific & Engineering Protocol (`nagi-quant-theory`)

Every research sprint and coding session inside this repository MUST obey these invariants:

## 1. Mathematics First (Lean 4 Gate Before Cloud Spend)
- **Prove before you burn GPUs.** Every new algorithmic claim (allocation rule, optimizer update, projection formula, loss surrogate) should be formalized in `formal/Pillar<N>_*.lean` using pure Lean 4 core (no Mathlib bloat, zero `sorry`, zero custom axioms) with a concrete `QField` rational non-vacuity witness before launching expensive 30B GPU runs.
- Run `./formal/verify_all.sh` and commit the updated receipt under `formal/receipts/` whenever modifying or adding a proof file.
- Never claim a theorem is verified unless `lean` exited `0`, grep confirms `0` occurrences of `sorry`/`axiom`, and `#print axioms` lists only `[propext, Classical.choice, Quot.sound]` (or empty).

## 2. Hard Empirical & Systems Invariants
- **Bit-Exact Codec Verification:** Every differentiable GGUF codec must pass `0.0` FP32 init diff vs upstream `gguf.quants` / `ggml-quants.c`, `0`-byte lossless roundtrip, and exact post-patch repack parity in `tests/`.
- **Step-0 Parity Gate:** Before training any new architecture in PyTorch, verify exact Top-1 token match (`3/3`) and tight logprob parity (`max_lp_diff < 0.05`) directly against unmodified stock `llama-server` on the exact `.gguf` checkpoint.
- **Step-1 Non-Zero Gradient Gate:** Assert strictly positive finite gradients on shallowest block, deepest block, RMSNorms, LM head, and all discrete parameter groups on Step 1.
- **Zero Contamination:** Programmatically assert `0` normalized-string overlaps between all calibration/rollout prompts and every evaluation benchmark (`MATH-500`, `HumanEval`, `MMLU-Pro`, `GSM8K`, `Strict JSON`).
- **Exact Byte-Size Discipline:** Comparisons at a bitrate tier must report exact file size in bytes and `GiB`, real tensor qtype inventory (guarding against silent `IQ4_NL` fallback on non-256-divisible dims!), and stock `llama-server` greedy (`temp=0.0, top_k=1, top_p=1.0`) scores.

## 3. Fail-Fast Cloud Safety & Honest Reporting
- **Explicit Budget & Dual Fail-Fast Gates:** Every GPU experiment starts with a pre-registered fail-fast gate (e.g., held-out 3-domain KL + Top-1 Argmax Flip Rate) checked BEFORE running expensive full benchmark suites.
- **Record Negative Results Permanently:** Never discard or hide a null or negative result. Archive the raw JSON receipt in `experiments/receipts/`, record it in `experiments/INDEX.md` and `theory/01_EMPIRICAL_SYNTHESIS.md`, and extract the mathematical boundary law into `formal/` and `theory/03_OPEN_PROBLEMS.md`.
- **No Uncommitted Large Binaries:** Keep `.gguf` weights, `.pt` caches, and Lean binaries out of Git (store checkpoints on Hugging Face / Modal Volumes; link receipts and hashes here).
