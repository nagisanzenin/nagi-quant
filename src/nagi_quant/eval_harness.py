"""Evaluation harness for UniLUT-3: Top-K+Tail KL, reasoning extractors, strict JSON, and Kill Gates."""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import os
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import jsonschema
import torch
import torch.nn.functional as F


@torch.no_grad()
def extract_topk_tail_teacher(
    logits: torch.Tensor,
    top_k: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract compact Top-K + Tail-Bucket FP16 teacher targets from logits (..., V).

    Returns:
        topk_indices: int32 (..., K)
        topk_probs: float16 (..., K)
        tail_prob: float16 (..., 1)
    """
    vocab_size = logits.shape[-1]
    k = min(top_k, vocab_size)
    probs = F.softmax(logits.float(), dim=-1)
    topk_probs, topk_indices = torch.topk(probs, k=k, dim=-1)
    tail_prob = (1.0 - topk_probs.sum(dim=-1, keepdim=True)).clamp(min=0.0)
    return (
        topk_indices.to(torch.int32),
        topk_probs.to(torch.float16),
        tail_prob.to(torch.float16),
    )


def topk_tail_forward_kl(
    student_logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_probs: torch.Tensor,
    tail_prob: torch.Tensor,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Differentiable Top-K + Tail-Bucket Forward KL(P_teacher || Q_student) in FP32."""
    log_q = F.log_softmax(student_logits.float(), dim=-1)
    idx = topk_indices.long()
    log_q_top = log_q.gather(dim=-1, index=idx)

    # Numerically safe tail probability Q_tail = max(1 - sum_{v in top_k} Q(v), eps)
    q_top_sum = log_q_top.exp().sum(dim=-1, keepdim=True)
    q_tail = (1.0 - q_top_sum).clamp(min=eps)

    p_top = topk_probs.float().clamp(min=0.0)
    p_tail = tail_prob.float().clamp(min=0.0)

    # Renormalize slightly in case of FP16 rounding so P_top + P_tail == 1
    p_total = (p_top.sum(dim=-1, keepdim=True) + p_tail).clamp(min=eps)
    p_top = p_top / p_total
    p_tail = p_tail / p_total

    p_top_safe = p_top.clamp(min=eps)
    p_tail_safe = p_tail.clamp(min=eps)

    kl_top = torch.where(
        p_top > 0.0,
        p_top * (p_top_safe.log() - log_q_top),
        torch.zeros_like(p_top),
    ).sum(dim=-1)

    kl_tail = torch.where(
        p_tail > 0.0,
        p_tail * (p_tail_safe.log() - q_tail.log()),
        torch.zeros_like(p_tail),
    ).squeeze(-1)

    return (kl_top + kl_tail).mean()


def exact_full_vocab_forward_kl(
    teacher_logits: torch.Tensor,
    student_logits: torch.Tensor,
) -> torch.Tensor:
    """Exact full-vocabulary Forward KL(P_teacher || Q_student) in FP32."""
    log_p = F.log_softmax(teacher_logits.float(), dim=-1)
    log_q = F.log_softmax(student_logits.float(), dim=-1)
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# Reasoning & Strict JSON Evaluation
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


def extract_gsm8k_answer(text: str) -> Optional[str]:
    """Extract normalized final numeric answer from GSM8K completion."""
    if "####" in text:
        tail = text.split("####")[-1]
        m = _NUM_RE.search(tail)
        if m:
            return _normalize_number(m.group(0))
    matches = _NUM_RE.findall(text)
    if not matches:
        return None
    return _normalize_number(matches[-1])


def _normalize_number(raw: str) -> str:
    cleaned = raw.replace(",", "").replace("$", "").strip()
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned or "0"


def extract_math_boxed(text: str) -> Optional[str]:
    """Extract the contents of the last balanced \\boxed{...} expression."""
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    i = idx + len(marker)
    depth = 1
    out: List[str] = []
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
        i += 1
    if depth != 0:
        return None
    return "".join(out).strip()


def canonicalize_math_latex(raw: Optional[str]) -> str:
    """Canonicalize a MATH-500 boxed LaTeX string without external dependencies.

    Normalizes harmless formatting variants that raw-string matching falsely penalizes:
    `\\dfrac/\\tfrac/\\cfrac`, `\\left/\\right`, spacing commands (`\\!`, `\\,`, `\\;`, `\\:`),
    brace-omitted single-char `\\frac14 -> \\frac{1}{4}` & `\\sqrt2 -> \\sqrt{2}`,
    `\\text/\\mathrm/\\mbox` wrappers, degree/percent/currency/common trailing units,
    and outer whitespace/dollar signs.
    """
    if not raw:
        return ""
    s = str(raw).strip()
    s = s.strip("$").strip().rstrip(".")
    # Replace \text{...}, \mathrm{...}, \textbf{...}, \mathbf{...}, \mbox{...} iteratively
    for _ in range(3):
        s_new = re.sub(r"\\(?:text|mathrm|textbf|mathbf|mbox|operatorname)\s*\{([^{}]*)\}", r"\1", s)
        if s_new == s:
            break
        s = s_new
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("\\cfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    # Strip LaTeX thin/medium/thick/hard spaces WITHOUT eating the second backslash of a `\\ ` row break!
    s = re.sub(r"(?<!\\)\\[!,:; ]", "", s)
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    s = s.replace("\\%", "").replace("%", "")
    # Normalize \frac ab, \frac a{b}, \frac{a}b -> \frac{a}{b}
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*(\{[^{}]+\})", r"\\frac{\1}\2", s)
    s = re.sub(r"\\frac\s*(\{[^{}]+\})\s*([0-9a-zA-Z])", r"\\frac\1{\2}", s)
    s = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    # Strip trailing common English units (e.g., "inches^2", "degrees", "cm^{2}", "meters", "sq units")
    s = re.sub(
        r"\s*(?:degrees?|deg|inches?(?:\^\{?\d+\}?)?|in(?:\^\{?\d+\}?)?|cm(?:\^\{?\d+\}?)?|mm(?:\^\{?\d+\}?)?|meters?(?:\^\{?\d+\}?)?|feet|ft(?:\^\{?\d+\}?)?|miles?|hours?|minutes?|seconds?|dollars?|cents?|units?(?:\^\{?\d+\}?)?|square\s+units?)\s*$",
        "",
        s,
        flags=re.IGNORECASE,
    )
    # Normalize simple inline fractions like -1/3 -> -\frac{1}{3} inside matrices/expressions when comparing
    s = re.sub(r"\s+", "", s)
    return s


def _try_numeric_or_symbolic_equal(cp: str, cg: str) -> bool:
    """Zero-dependency Fraction/float equivalence with optional SymPy fallback when installed."""
    from fractions import Fraction
    import math as _math

    def _to_py_expr(x: str) -> Optional[str]:
        if not x or any(tok in x for tok in ("\\begin", "\\cup", "\\infty", "\\pm", "=", "<", ">")):
            return None
        # Strip ONLY thousands-separator commas (e.g. 1,000 -> 1000); reject list commas like "1,2"
        y = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", x)
        if "," in y:
            return None
        for _ in range(4):
            y2 = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", y)
            if y2 == y:
                break
            y = y2
        for _ in range(3):
            y2 = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", y)
            if y2 == y:
                break
            y = y2
        for _ in range(3):
            y2 = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", y)
            if y2 == y:
                break
            y = y2
        if "{" in y or "}" in y:
            return None
        y = y.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace("^", "**")
        y = re.sub(r"(\d)(sqrt|pi|\()", r"\1*\2", y)
        y = re.sub(r"(\))(sqrt|pi|\d|\()", r"\1*\2", y)
        y = re.sub(r"(pi)(\(|\d|sqrt)", r"\1*\2", y)
        return y

    ep_s, eg_s = _to_py_expr(cp), _to_py_expr(cg)
    if ep_s is None or eg_s is None:
        return False

    # 1. Exact rational Fraction check for pure rational strings (e.g. "0.25" vs "1/4")
    _rat_re = re.compile(r"^[-+0-9./()\s*]+$")
    if _rat_re.fullmatch(ep_s) and _rat_re.fullmatch(eg_s):
        try:
            def _eval_frac(expr: str) -> Fraction:
                # Safe AST evaluator restricted to numbers and +-*/**
                import ast
                node = ast.parse(expr, mode="eval").body
                def _ev(n: ast.AST) -> Fraction:
                    if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
                        return Fraction(str(n.value))
                    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
                        return -_ev(n.operand)
                    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.UAdd):
                        return _ev(n.operand)
                    if isinstance(n, ast.BinOp):
                        a, b = _ev(n.left), _ev(n.right)
                        if isinstance(n.op, ast.Add):
                            return a + b
                        if isinstance(n.op, ast.Sub):
                            return a - b
                        if isinstance(n.op, ast.Mult):
                            return a * b
                        if isinstance(n.op, ast.Div):
                            return a / b
                        if isinstance(n.op, ast.Pow) and b.denominator == 1 and abs(b.numerator) <= 20:
                            return a ** b.numerator
                    raise ValueError("unsupported")
                return _ev(node)
            if _eval_frac(ep_s) == _eval_frac(eg_s):
                return True
        except Exception:
            pass

    # 2. Pure constant float check (e.g. sqrt/pi expressions without free variables)
    _const_re = re.compile(r"^[0-9.+\-*/()\s]|sqrt|pi")
    if re.fullmatch(r"[0-9.+\-*/()\s]*(?:(?:sqrt|pi)[0-9.+\-*/()\s]*)*", ep_s) and re.fullmatch(
        r"[0-9.+\-*/()\s]*(?:(?:sqrt|pi)[0-9.+\-*/()\s]*)*", eg_s
    ):
        try:
            env = {"__builtins__": {}, "sqrt": _math.sqrt, "pi": _math.pi}
            vp = float(eval(ep_s, env, {}))
            vg = float(eval(eg_s, env, {}))
            if _math.isfinite(vp) and _math.isfinite(vg) and abs(vp - vg) <= 1e-9 * max(1.0, abs(vg)):
                return True
        except Exception:
            pass

    # 3. Optional SymPy exact symbolic check if installed
    try:
        import sympy  # type: ignore
        ep_sym = sympy.sympify(re.sub(r"(\d)([a-zA-Z])", r"\1*\2", ep_s))
        eg_sym = sympy.sympify(re.sub(r"(\d)([a-zA-Z])", r"\1*\2", eg_s))
        if ep_sym.free_symbols == eg_sym.free_symbols and sympy.simplify(ep_sym - eg_sym) == 0:
            return True
    except Exception:
        pass
    return False


def math_answers_equiv_v2(pred: Optional[str], gold: Optional[str]) -> bool:
    """Canonical + algebraic equivalence grader for MATH-500 (zero false-negative LaTeX normalization)."""
    if pred is None or gold is None:
        return False
    if str(pred).strip() == str(gold).strip():
        return True
    cp = canonicalize_math_latex(pred)
    cg = canonicalize_math_latex(gold)
    if not cp or not cg:
        return False
    if cp == cg:
        return True
    # Strip outer parens for single choice labels like "(C)" vs "C"
    if cp.strip("()") == cg.strip("()") and len(cg.strip("()")) <= 3:
        return True
    # Strip simple variable assignment / set membership prefix ("x=5" vs "5", "x\in[-2,7]" vs "[-2,7]")
    if "\\in" in cg and "\\in" not in cp and cg.split("\\in", 1)[1] == cp:
        return True
    if "\\in" in cp and "\\in" not in cg and cp.split("\\in", 1)[1] == cg:
        return True
    if "=" in cg and "=" not in cp and cg.split("=", 1)[1] == cp:
        return True
    if "=" in cp and "=" not in cg and cp.split("=", 1)[1] == cg:
        return True
    # Equation with identical LHS ("y=-2x+0" vs "y=-2x")
    if "=" in cp and "=" in cg:
        lp, rp = cp.split("=", 1)
        lg, rg = cg.split("=", 1)
        if lp == lg:
            rp_clean = re.sub(r"[+-]0(?![0-9.])", "", rp)
            rg_clean = re.sub(r"[+-]0(?![0-9.])", "", rg)
            if rp_clean == rg_clean or math_answers_equiv_v2(rp_clean, rg_clean):
                return True
    # Base-subscript match when question asks for base-b digits and model writes bare digits (e.g. "52" vs "52_8" / "4210_{5}")
    m_base = re.fullmatch(r"([0-9A-Fa-f]+)_(?:\{([0-9]+)\}|([0-9]))", cg)
    if m_base and cp == m_base.group(1):
        return True
    # Expand a \pm b vs "a-b,a+b" / "a+b,a-b"
    if "\\pm" in cg and "\\pm" not in cp and "," in cp:
        a, b = cg.split("\\pm", 1)
        cand_set = {f"{a}-{b}", f"{a}+{b}"}
        parts = [p.strip() for p in cp.split(",")]
        if len(parts) == 2 and set(parts) == cand_set:
            return True
    # Matrix / column-vector element-wise comparison (\begin{pmatrix}...\end{pmatrix}, including tuple vs 1-col vector)
    _mat_pat = r"^\\begin\{[pbvBV]?matrix\}|\\end\{[pbvBV]?matrix\}$"
    has_mat_p = bool(re.search(r"\\begin\{[pbvBV]?matrix\}", cp))
    has_mat_g = bool(re.search(r"\\begin\{[pbvBV]?matrix\}", cg))
    if has_mat_p and has_mat_g:
        inner_p = re.sub(_mat_pat, "", cp)
        inner_g = re.sub(_mat_pat, "", cg)
        cells_p = re.split(r"\\\\|&", inner_p)
        cells_g = re.split(r"\\\\|&", inner_g)
        if len(cells_p) == len(cells_g) and all(math_answers_equiv_v2(a, b) for a, b in zip(cells_p, cells_g)):
            return True
    if has_mat_g and not has_mat_p and cp.startswith("(") and cp.endswith(")") and "&" not in cg:
        cells_g = re.split(r"\\\\", re.sub(_mat_pat, "", cg))
        cells_p = cp[1:-1].split(",")
        if len(cells_p) == len(cells_g) and len(cells_p) > 1 and all(math_answers_equiv_v2(a, b) for a, b in zip(cells_p, cells_g)):
            return True
    # Ordered tuples & intervals including half-open "(3/5,8/3]" vs "(\frac{3}{5},\frac{8}{3}]"
    if len(cp) >= 4 and len(cg) >= 4 and cp[0] == cg[0] and cp[-1] == cg[-1] and cp[0] in "([{" and cp[-1] in ")]}":
        ep_list = cp[1:-1].split(",")
        eg_list = cg[1:-1].split(",")
        if len(ep_list) == len(eg_list) and len(ep_list) > 1:
            if all(math_answers_equiv_v2(a, b) for a, b in zip(ep_list, eg_list)):
                return True
    # Direct numeric/Fraction/SymPy equivalence
    if _try_numeric_or_symbolic_equal(cp, cg):
        return True
    return False


def build_strict_json_benchmark(num_cases: int = 200) -> List[Dict[str, Any]]:
    """Generate deterministic structured-output prompts paired with strict JSON Schemas."""
    schema_templates = [
        {
            "family": "incident_ticket",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["ticket_id", "severity", "service", "affected_hosts", "mitigated"],
                "properties": {
                    "ticket_id": {"type": "string", "pattern": "^INC-[0-9]{4}$"},
                    "severity": {"type": "string", "enum": ["SEV1", "SEV2", "SEV3", "SEV4"]},
                    "service": {"type": "string", "minLength": 2},
                    "affected_hosts": {"type": "integer", "minimum": 0},
                    "mitigated": {"type": "boolean"},
                },
            },
            "prompt_fn": lambda idx: (
                f"Return ONLY a valid JSON object (no markdown fences) for incident INC-{1000 + idx}: "
                f"severity={'SEV' + str((idx % 4) + 1)}, service=edge-proxy-{idx % 7}, "
                f"affected_hosts={(idx * 3) % 25}, mitigated={'true' if idx % 2 == 0 else 'false'}."
            ),
        },
        {
            "family": "tool_call",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["tool", "arguments", "timeout_ms"],
                "properties": {
                    "tool": {"type": "string", "enum": ["sql_query", "http_get", "kv_put"]},
                    "arguments": {
                        "type": "object",
                        "required": ["target", "dry_run"],
                        "properties": {
                            "target": {"type": "string", "minLength": 1},
                            "dry_run": {"type": "boolean"},
                        },
                        "additionalProperties": False,
                    },
                    "timeout_ms": {"type": "integer", "minimum": 100, "maximum": 60000},
                },
            },
            "prompt_fn": lambda idx: (
                f"Return ONLY a valid JSON object (no markdown fences) for a tool call with "
                f"tool={['sql_query', 'http_get', 'kv_put'][idx % 3]}, "
                f"arguments.target=node_{idx}, arguments.dry_run={'true' if idx % 3 == 0 else 'false'}, "
                f"timeout_ms={500 + (idx % 20) * 250}."
            ),
        },
        {
            "family": "invoice_line",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["invoice_no", "currency", "items", "total"],
                "properties": {
                    "invoice_no": {"type": "string", "minLength": 4},
                    "currency": {"type": "string", "enum": ["USD", "EUR", "JPY"]},
                    "items": {
                        "type": "array",
                        "minItems": 1,
                        "items": {
                            "type": "object",
                            "additionalProperties": False,
                            "required": ["sku", "qty", "unit_price"],
                            "properties": {
                                "sku": {"type": "string"},
                                "qty": {"type": "integer", "minimum": 1},
                                "unit_price": {"type": "number", "minimum": 0},
                            },
                        },
                    },
                    "total": {"type": "number", "minimum": 0},
                },
            },
            "prompt_fn": lambda idx: (
                f"Return ONLY a valid JSON object (no markdown fences) for invoice INV-{2000 + idx} in "
                f"{['USD', 'EUR', 'JPY'][idx % 3]} with 1 item sku=SKU-{idx % 99:02d}, "
                f"qty={(idx % 5) + 1}, unit_price=10.5, total={((idx % 5) + 1) * 10.5:.1f}."
            ),
        },
        {
            "family": "route_config",
            "schema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["path", "methods", "rate_limit_rps", "auth_required"],
                "properties": {
                    "path": {"type": "string", "pattern": "^/"},
                    "methods": {
                        "type": "array",
                        "minItems": 1,
                        "items": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]},
                    },
                    "rate_limit_rps": {"type": "integer", "minimum": 1},
                    "auth_required": {"type": "boolean"},
                },
            },
            "prompt_fn": lambda idx: (
                f"Return ONLY a valid JSON object (no markdown fences) for route /v1/items/{idx % 12}, "
                f"methods=['GET', 'POST'], rate_limit_rps={50 + (idx % 10) * 10}, auth_required=true."
            ),
        },
    ]

    cases: List[Dict[str, Any]] = []
    for i in range(num_cases):
        tpl = schema_templates[i % len(schema_templates)]
        schema_str = json.dumps(tpl["schema"])
        base_prompt = tpl["prompt_fn"](i)
        cases.append(
            {
                "id": f"json_{i:04d}",
                "family": tpl["family"],
                "prompt": f"{base_prompt}\nYou MUST follow this exact JSON Schema (exact field names, no extra keys):\n{schema_str}",
                "schema": tpl["schema"],
            }
        )
    return cases


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


def evaluate_json_schema_compliance(
    outputs: Sequence[str],
    schemas: Sequence[Mapping[str, Any]],
) -> Dict[str, float]:
    """Validate model outputs against strict JSON Schemas (both raw strict & fence-stripped)."""
    if len(outputs) != len(schemas) or not outputs:
        raise ValueError("outputs and schemas must be non-empty and have equal length")

    n = len(outputs)
    strict_pass = 0
    fenced_pass = 0
    parse_errors = 0
    schema_errors = 0

    for raw, schema in zip(outputs, schemas):
        # Raw strict check (must be pure JSON without extra prose or fences)
        try:
            obj = json.loads(raw.strip())
            jsonschema.validate(instance=obj, schema=schema)
            strict_pass += 1
            fenced_pass += 1
            continue
        except (json.JSONDecodeError, jsonschema.ValidationError):
            pass

        # Fence-stripped check
        cleaned = _strip_json_fences(raw)
        try:
            obj2 = json.loads(cleaned)
        except json.JSONDecodeError:
            parse_errors += 1
            continue
        try:
            jsonschema.validate(instance=obj2, schema=schema)
            fenced_pass += 1
        except jsonschema.ValidationError:
            schema_errors += 1

    return {
        "n": float(n),
        "strict_pass_rate": strict_pass / n,
        "fenced_pass_rate": fenced_pass / n,
        "parse_error_rate": parse_errors / n,
        "schema_error_rate": schema_errors / n,
    }


_QMARK_SPIRAL_RE = re.compile(r"(?:\?+\s+){7,}\?+|\?{16,}")
_PARENS_QQ_SPIRAL_RE = re.compile(r"(?:\(\?\?\)\s*){6,}")
_ARITH_INT_RE = re.compile(r"(?<![A-Za-z0-9_.])-?\d+(?![A-Za-z0-9_.])")
_CONSEC_MOTIF_RES: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(rf"([^\s]{{{m}}})(?:\s*\1){{12,}}") for m in range(1, 9)
)


def _check_channel1_16gram(
    seq: Sequence[Any],
    ngram: int = 16,
    repeat_threshold: int = 5,
) -> bool:
    if len(seq) < ngram * repeat_threshold:
        return False
    grams = [tuple(seq[i : i + ngram]) for i in range(len(seq) - ngram + 1)]
    return Counter(grams).most_common(1)[0][1] >= repeat_threshold


def _check_channel2_motif(
    text: str,
    completion_tokens: Optional[int] = None,
) -> bool:
    if not text:
        return False
    long_enough = (completion_tokens >= 512) if (completion_tokens is not None) else (len(text) >= 1500)
    if not long_enough:
        return False
    if _QMARK_SPIRAL_RE.search(text) or _PARENS_QQ_SPIRAL_RE.search(text):
        return True
    tail = text[-512:]
    if len(tail) >= 128:
        wtoks = tail.split()
        if wtoks:
            tok_counts = Counter(t for t in wtoks if 1 <= len(t) <= 8)
            for tok, cnt in tok_counts.most_common(5):
                if (cnt * len(tok)) / len(tail) > 0.30:
                    return True
        for pat in _CONSEC_MOTIF_RES:
            if max((len(m.group(0)) for m in pat.finditer(tail)), default=0) / len(tail) > 0.30:
                return True
    return False


def _check_channel3_arithmetic_spiral(
    text: str,
    completion_tokens: Optional[int] = None,
) -> bool:
    if not text:
        return False
    long_enough = (completion_tokens >= 1024) if (completion_tokens is not None) else (len(text) >= 3000)
    if not long_enough:
        return False
    tail3 = text[-3000:]
    nums: List[int] = []
    for m in _ARITH_INT_RE.finditer(tail3):
        raw = m.group(0)
        if len(raw) <= 12:
            nums.append(int(raw))
    if len(nums) < 25:
        return False
    run_len = 1
    prev_d: Optional[int] = None
    for i in range(1, len(nums)):
        d = nums[i] - nums[i - 1]
        if d != 0 and abs(d) <= 100 and d == prev_d:
            run_len += 1
            if run_len >= 25:
                return True
        elif d != 0 and abs(d) <= 100:
            prev_d = d
            run_len = 2
        else:
            prev_d = None
            run_len = 1
    return False


def _detect_single_generation_health(
    text: str,
    *,
    token_ids: Optional[Sequence[int]] = None,
    completion_tokens: Optional[int] = None,
    max_tokens: Optional[int] = None,
    ngram: int = 16,
    repeat_threshold: int = 5,
) -> Dict[str, Any]:
    seq_for_ch1: Sequence[Any] = token_ids if token_ids is not None else text.split()
    ch1 = _check_channel1_16gram(seq_for_ch1, ngram=ngram, repeat_threshold=repeat_threshold)
    ch3 = _check_channel3_arithmetic_spiral(text, completion_tokens=completion_tokens)
    ch2 = _check_channel2_motif(text, completion_tokens=completion_tokens)
    if ch3:
        reason = "arithmetic_spiral"
    elif ch2:
        reason = "motif"
    elif ch1:
        reason = "16gram"
    else:
        reason = ""
    is_loop = bool(reason)
    is_truncated = bool(
        completion_tokens is not None
        and max_tokens is not None
        and int(completion_tokens) >= int(max_tokens) - 4
    )
    return {
        "is_loop": is_loop,
        "loop_reason": reason,
        "is_truncated": is_truncated,
        "completion_tokens": completion_tokens,
        "char_len": len(text),
        "infinite_loop_rate": 1.0 if is_loop else 0.0,
        "channels": {
            "16gram": ch1,
            "motif": ch2,
            "arithmetic_spiral": ch3,
        },
    }


def analyze_generation_health(
    token_sequences: Union[str, Sequence[Sequence[int]], None] = None,
    ngram: int = 16,
    repeat_threshold: int = 5,
    *,
    text: Optional[str] = None,
    token_ids: Optional[Sequence[int]] = None,
    completion_tokens: Optional[int] = None,
    max_tokens: Optional[int] = None,
    texts: Optional[Sequence[str]] = None,
    completion_tokens_list: Optional[Sequence[Optional[int]]] = None,
) -> Dict[str, Any]:
    """3-channel generation health & loop detector (16-gram, short-motif spiral, arithmetic spiral).

    Supports BOTH:
      1. Single-generation mode: `analyze_generation_health(text, completion_tokens=..., max_tokens=..., token_ids=...)`
         returning `is_loop`, `is_truncated`, `loop_reason`, `channels`, etc.
      2. Legacy batch mode: `analyze_generation_health(token_sequences, ngram=16, repeat_threshold=5, texts=..., ...)`
         returning `mean_tokens`, `p95_tokens`, `infinite_loop_rate`, plus `n_loops`, `loop_reasons`, `per_item_reasons`.
    """
    if isinstance(token_sequences, str) or text is not None:
        raw_text = token_sequences if isinstance(token_sequences, str) else (text or "")
        return _detect_single_generation_health(
            raw_text,
            token_ids=token_ids,
            completion_tokens=completion_tokens,
            max_tokens=max_tokens,
            ngram=ngram,
            repeat_threshold=repeat_threshold,
        )

    seqs = list(token_sequences) if token_sequences is not None else []
    if not seqs:
        return {
            "mean_tokens": 0.0,
            "p95_tokens": 0.0,
            "infinite_loop_rate": 0.0,
            "n_loops": 0,
            "is_loop": False,
            "loop_reason": "",
            "loop_reasons": {"16gram": 0, "motif": 0, "arithmetic_spiral": 0},
            "per_item_reasons": [],
        }

    lengths = sorted(len(seq) for seq in seqs)
    n = len(lengths)
    mean_len = sum(lengths) / n
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    p95_len = float(lengths[p95_idx])

    reason_counts = {"16gram": 0, "motif": 0, "arithmetic_spiral": 0}
    per_item_reasons: List[str] = []
    loop_count = 0
    for i, seq in enumerate(seqs):
        ch1 = _check_channel1_16gram(seq, ngram=ngram, repeat_threshold=repeat_threshold)
        item_text = texts[i] if (texts is not None and i < len(texts)) else ""
        item_ct: Optional[int] = None
        if completion_tokens_list is not None and i < len(completion_tokens_list):
            item_ct = completion_tokens_list[i]
        elif item_text:
            item_ct = len(seq)
        ch3 = _check_channel3_arithmetic_spiral(item_text, completion_tokens=item_ct) if item_text else False
        ch2 = _check_channel2_motif(item_text, completion_tokens=item_ct) if item_text else False
        if ch3:
            reason = "arithmetic_spiral"
        elif ch2:
            reason = "motif"
        elif ch1:
            reason = "16gram"
        else:
            reason = ""
        per_item_reasons.append(reason)
        if reason:
            loop_count += 1
            reason_counts[reason] += 1

    first_reason = next((r for r in per_item_reasons if r), "")
    return {
        "mean_tokens": mean_len,
        "p95_tokens": p95_len,
        "infinite_loop_rate": loop_count / n,
        "n_loops": loop_count,
        "is_loop": loop_count > 0,
        "loop_reason": first_reason,
        "loop_reasons": reason_counts,
        "per_item_reasons": per_item_reasons,
    }


def check_vllm_pytorch_logit_match(
    pytorch_logits: torch.Tensor,
    vllm_logits: torch.Tensor,
    max_abs_tol: float = 1e-2,
    min_top1: float = 0.999,
) -> Dict[str, Any]:
    """Verify serving backend (vLLM) matches PyTorch reference logits before Gate 1B."""
    if pytorch_logits.shape != vllm_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: {tuple(pytorch_logits.shape)} vs {tuple(vllm_logits.shape)}"
        )
    diff = (pytorch_logits.float() - vllm_logits.float()).abs()
    max_abs = float(diff.max().item())
    top1_pt = pytorch_logits.argmax(dim=-1)
    top1_vl = vllm_logits.argmax(dim=-1)
    top1_agree = float((top1_pt == top1_vl).float().mean().item())
    passed = (max_abs <= max_abs_tol) and (top1_agree >= min_top1)
    return {
        "passed": passed,
        "max_abs_diff": max_abs,
        "top1_agreement": top1_agree,
        "max_abs_tol": max_abs_tol,
        "min_top1": min_top1,
    }


# ---------------------------------------------------------------------------
# Pre-Registered Kill Gate Evaluators
# ---------------------------------------------------------------------------

def evaluate_gate1a_verdict(
    arm_kl_by_domain: Mapping[str, Mapping[str, float]],
    prereg: Mapping[str, Any],
) -> Dict[str, Any]:
    """Compute automated Gate 1A verdict (STRONG_PASS / PASS / BORDERLINE / KILL)."""
    cfg = prereg["kill_gates"]["gate_1a_kl"]
    base_arm = cfg["baseline_arm"]
    if base_arm not in arm_kl_by_domain:
        raise KeyError(f"Missing baseline arm {base_arm} in results")

    base_kl = arm_kl_by_domain[base_arm]
    domains = list(base_kl.keys())
    arm_reports: Dict[str, Any] = {}
    best_min_red = -1e9
    best_arm = None

    for arm in cfg["candidate_arms"]:
        if arm not in arm_kl_by_domain:
            continue
        red_pct = {}
        for d in domains:
            b = max(float(base_kl[d]), 1e-12)
            c = float(arm_kl_by_domain[arm][d])
            red_pct[d] = 100.0 * (b - c) / b
        min_red = min(red_pct.values())
        mean_red = sum(red_pct.values()) / len(red_pct)
        arm_reports[arm] = {
            "rel_reduction_pct_by_domain": red_pct,
            "min_rel_reduction_pct": min_red,
            "mean_rel_reduction_pct": mean_red,
        }
        if min_red > best_min_red:
            best_min_red = min_red
            best_arm = arm

    if best_min_red >= cfg["strong_pass_rel_kl_reduction_pct"]:
        verdict = "STRONG_PASS"
    elif best_min_red >= cfg["pass_min_rel_kl_reduction_pct_all_domains"]:
        verdict = "PASS"
    elif best_min_red < cfg["kill_below_rel_kl_reduction_pct"]:
        verdict = "KILL"
    else:
        verdict = "BORDERLINE"

    return {
        "gate": "Gate 1A (3-Domain Held-Out KL)",
        "verdict": verdict,
        "best_candidate_arm": best_arm,
        "best_min_rel_reduction_pct": best_min_red,
        "arms": arm_reports,
    }


def evaluate_gate1b_verdict(
    arm_scores_pct: Mapping[str, Mapping[str, float]],
    prereg: Mapping[str, Any],
    candidate_arm: str,
    token_inflation_ratio: float = 1.0,
    infinite_loop_rate: float = 0.0,
) -> Dict[str, Any]:
    """Compute automated Gate 1B reasoning/JSON verdict."""
    cfg = prereg["kill_gates"]["gate_1b_reasoning"]
    base_arm = cfg["baseline_arm"]
    peer_arm = cfg["external_peer_arm"]

    tasks = ["gsm8k", "math500", "strict_json"]
    cand_avg = sum(float(arm_scores_pct[candidate_arm][t]) for t in tasks) / len(tasks)
    base_avg = sum(float(arm_scores_pct[base_arm][t]) for t in tasks) / len(tasks)
    delta_shq = cand_avg - base_avg

    delta_peer = None
    if peer_arm in arm_scores_pct:
        peer_avg = sum(float(arm_scores_pct[peer_arm][t]) for t in tasks) / len(tasks)
        delta_peer = cand_avg - peer_avg

    health_ok = (
        token_inflation_ratio <= cfg["max_mean_token_inflation_ratio"]
        and infinite_loop_rate <= cfg["max_infinite_loop_rate"]
    )
    if not health_ok:
        verdict = "KILL_DEGENERATE_OUTPUT"
    elif delta_shq >= cfg["pass_min_avg_delta_pp_vs_shq"] and (
        delta_peer is None or delta_peer >= cfg["pass_min_avg_delta_pp_vs_iq3_xxs"]
    ):
        verdict = "PASS"
    elif delta_shq < cfg["kill_below_avg_delta_pp_vs_shq"]:
        verdict = "KILL"
    else:
        verdict = "BORDERLINE"

    return {
        "gate": "Gate 1B (Reasoning + Strict JSON)",
        "verdict": verdict,
        "candidate_arm": candidate_arm,
        "candidate_avg_pct": cand_avg,
        "baseline_avg_pct": base_avg,
        "delta_vs_shq_pp": delta_shq,
        "delta_vs_iq3_xxs_pp": delta_peer,
        "token_inflation_ratio": token_inflation_ratio,
        "infinite_loop_rate": infinite_loop_rate,
    }


def merge_pooled_eval_v2_receipts(
    receipt_dirs: Sequence[Union[str, Path]],
    out_dir: Optional[Union[str, Path]] = None,
    *,
    cache_dir: Optional[Union[str, Path]] = None,
    benches: Optional[Mapping[str, Any]] = None,
    expected_samples: int = 5,
    strict_coverage: bool = True,
    grade_he: bool = True,
) -> Dict[str, Any]:
    """Merge disjoint `pooled_eval_v2` receipts (e.g. n=3 + extra n=2 -> n=5) and grade via exact v2 + 3-channel audit."""
    import numpy as np
    from nagi_quant.run_post_rco import (
        _extract_mc_letter,
        _extract_mc_letter_v2,
        _grade_humaneval_one,
        _load_eval_benchmarks,
    )

    if not receipt_dirs:
        raise ValueError("receipt_dirs must be a non-empty sequence of receipt directories or .jsonl.gz files")
    k_exp = max(1, int(expected_samples))

    completed: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    key_source: Dict[Tuple[str, int, int], str] = {}
    meta_summaries: List[Dict[str, Any]] = []
    shard_flagged_loops: Dict[Tuple[str, int, int], str] = {}
    source_paths: List[str] = []

    for raw_dir in receipt_dirs:
        p = Path(raw_dir)
        source_paths.append(str(p))
        if p.is_file():
            raw_gz = p
            sum_json = p.parent / "pooled_eval_v2_summary.json"
        else:
            raw_gz = p / "raw_responses.jsonl.gz"
            sum_json = p / "pooled_eval_v2_summary.json"
        if not raw_gz.exists():
            raise FileNotFoundError(f"Missing raw_responses.jsonl.gz in {p}: {raw_gz}")
        shard_meta: Optional[Dict[str, Any]] = None
        if sum_json.exists():
            try:
                shard_meta = json.loads(sum_json.read_text(encoding="utf-8"))
                if isinstance(shard_meta, dict):
                    meta_summaries.append(shard_meta)
            except Exception:
                shard_meta = None

        seen_in_this_file: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
        opener = gzip.open if raw_gz.suffix == ".gz" else open
        with opener(raw_gz, "rt", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                key = (str(rec["task"]), int(rec["idx"]), int(rec.get("sample_id", 0)))
                norm_rec = {
                    "task": key[0],
                    "idx": key[1],
                    "sample_id": key[2],
                    "prompt_tokens": int(rec.get("prompt_tokens", 0)),
                    "completion_tokens": int(rec.get("completion_tokens", 0)),
                    "reasoning_content": str(rec.get("reasoning_content") or ""),
                    "content": str(rec.get("content") or ""),
                }
                if key in seen_in_this_file:
                    if seen_in_this_file[key] != norm_rec:
                        raise ValueError(f"Conflicting duplicate {key} inside {raw_gz}")
                    continue
                seen_in_this_file[key] = norm_rec
                if key in completed:
                    raise ValueError(
                        f"Overlapping (task, idx, sample_id)={key} between {key_source[key]} and {p}; "
                        f"expected strictly disjoint receipts."
                    )
                completed[key] = norm_rec
                key_source[key] = str(p)

        # Preserve exact BPE /tokenize flagged_loops from each shard's sibling summary JSON
        if isinstance(shard_meta, dict):
            sa = shard_meta.get("strict_audit_v2")
            fl_raw = (sa.get("flagged_loops") if isinstance(sa, Mapping) else None) or shard_meta.get("flagged_loops")
            if isinstance(fl_raw, list):
                for fl in fl_raw:
                    if not isinstance(fl, Mapping):
                        continue
                    try:
                        fkey = (str(fl["task"]), int(fl["idx"]), int(fl.get("sample_id", 0)))
                    except (KeyError, TypeError, ValueError):
                        continue
                    if fkey in seen_in_this_file:
                        shard_flagged_loops[fkey] = str(fl.get("loop_reason") or "16gram")

    # Verify cross-shard metadata consistency when sibling summaries exist
    if len(meta_summaries) > 1:
        for field in ("gguf", "temperature", "top_p", "reasoning_effort"):
            vals = [ms.get(field) for ms in meta_summaries if ms.get(field) not in (None, "")]
            if len(vals) > 1:
                first = vals[0]
                for other in vals[1:]:
                    if isinstance(first, (int, float)) and isinstance(other, (int, float)):
                        if abs(float(first) - float(other)) > 1e-9:
                            raise ValueError(
                                f"Cross-shard metadata mismatch on '{field}': {first!r} != {other!r} "
                                f"across {source_paths}"
                            )
                    elif str(first) != str(other):
                        raise ValueError(
                            f"Cross-shard metadata mismatch on '{field}': {first!r} != {other!r} "
                            f"across {source_paths}"
                        )

    if benches is None:
        eff_cache = Path(cache_dir) if cache_dir is not None else Path("/results/cache")
        benches = _load_eval_benchmarks(eff_cache)

    task_order = ("math", "mmlu", "he", "json")
    present_tasks = [tk for tk in task_order if any(k[0] == tk for k in completed)]
    if strict_coverage:
        expected_by_task = {
            "math": (len(benches.get("math500", [])), k_exp),
            "mmlu": (len(benches.get("mmlu_pro_stem", [])), k_exp),
            "he": (len(benches.get("humaneval", [])), k_exp),
            "json": (len(benches.get("json200", [])), 1),
        }
        missing_keys: List[Tuple[str, int, int]] = []
        extra_keys: List[Tuple[str, int, int]] = []
        expected_key_set: set[Tuple[str, int, int]] = set()
        for tk, (n_items, n_sids) in expected_by_task.items():
            if n_items <= 0:
                continue
            for idx in range(n_items):
                for sid in range(n_sids):
                    ek = (tk, idx, sid)
                    expected_key_set.add(ek)
                    if ek not in completed:
                        missing_keys.append(ek)
        for k in completed:
            if k not in expected_key_set:
                extra_keys.append(k)
        if missing_keys or extra_keys:
            raise ValueError(
                f"Incomplete/mismatched merged coverage for expected_samples={k_exp}: "
                f"missing={len(missing_keys)} (first 5: {missing_keys[:5]}), "
                f"unexpected={len(extra_keys)} (first 5: {extra_keys[:5]})"
            )

    task_rank = {tk: i for i, tk in enumerate(task_order)}
    ordered_recs = [
        completed[k]
        for k in sorted(completed.keys(), key=lambda x: (task_rank.get(x[0], 99), x[1], x[2]))
    ]

    # Recover task_max_tokens from receipt summaries if available, else default 8192
    task_max_tokens: Dict[str, int] = {"math": 8192, "mmlu": 8192, "he": 8192, "json": 8192}
    for ms in meta_summaries:
        tmt = ms.get("task_max_tokens")
        if isinstance(tmt, Mapping):
            for tk in task_order:
                if tk in tmt and tmt[tk]:
                    task_max_tokens[tk] = int(tmt[tk])

    # 3-channel loop & truncation audit (legacy content-only + full reasoning+content,
    # unioned with exact BPE /tokenize flagged_loops from shard sibling summaries)
    legacy_loops = 0
    full_loops = 0
    loop_reasons_full: Dict[str, int] = {"16gram": 0, "motif": 0, "arithmetic_spiral": 0}
    flagged_loops: List[Dict[str, Any]] = []
    per_task_loop_counts: Dict[str, int] = {tk: 0 for tk in present_tasks}
    for rec in ordered_recs:
        tk = rec["task"]
        rec_key = (tk, rec["idx"], rec["sample_id"])
        mx = task_max_tokens.get(tk, 8192)
        c = rec["content"]
        r = rec["reasoning_content"]
        full_txt = f"{r}\n{c}" if r else c
        ct = int(rec["completion_tokens"])
        hl = analyze_generation_health(c, completion_tokens=None, max_tokens=mx)
        hf = analyze_generation_health(full_txt, completion_tokens=ct, max_tokens=mx)
        if hl["is_loop"]:
            legacy_loops += 1
        shard_rs = shard_flagged_loops.get(rec_key)
        if hf["is_loop"] or shard_rs is not None:
            full_loops += 1
            per_task_loop_counts[tk] = per_task_loop_counts.get(tk, 0) + 1
            rs = str(shard_rs) if shard_rs else str(hf["loop_reason"])
            loop_reasons_full[rs] = loop_reasons_full.get(rs, 0) + 1
            flagged_loops.append({
                "task": tk,
                "idx": rec["idx"],
                "sample_id": rec["sample_id"],
                "completion_tokens": ct,
                "loop_reason": rs,
            })

    n_total = len(ordered_recs)
    loop_rate_legacy_pct = round(100.0 * legacy_loops / max(1, n_total), 3)
    loop_rate_full_pct = round(100.0 * full_loops / max(1, n_total), 3)

    # Grade MATH
    math_ok = math_v2_ok = 0
    math_pct = math_v2_pct = math_avg_k_pct = math_maj_k_pct = math_pass_k_pct = 0.0
    math_flags: List[bool] = []
    math_v2_flags: List[bool] = []
    math_maj_flags: List[bool] = []
    math_per_sample_ok: List[int] = [0] * k_exp
    math_per_item_ok: List[int] = []
    if "math" in present_tasks:
        math_rows = list(benches.get("math500", []))
        math_idxs = sorted({k[1] for k in completed if k[0] == "math"})
        n_m = len(math_idxs)
        for idx in math_idxs:
            gold_raw = str(math_rows[idx]["answer"])
            gold_box = extract_math_boxed(f"\\boxed{{{gold_raw}}}")
            preds_k: List[str] = []
            item_ok = 0
            sids_present = sorted(k[2] for k in completed if k[0] == "math" and k[1] == idx)
            for sid in sids_present:
                rec = completed[("math", idx, sid)]
                pred = extract_math_boxed(rec["content"]) or extract_math_boxed(rec["reasoning_content"])
                ok_l = bool(pred == gold_box)
                ok_v2 = ok_l or math_answers_equiv_v2(pred, gold_raw)
                if sid == 0:
                    math_flags.append(ok_l)
                    math_v2_flags.append(ok_v2)
                if ok_v2:
                    item_ok += 1
                    if 0 <= sid < k_exp:
                        math_per_sample_ok[sid] += 1
                if pred:
                    preds_k.append(pred)
            math_per_item_ok.append(item_ok)
            if preds_k:
                canon_cnt = Counter(canonicalize_math_latex(p) for p in preds_k)
                top_c = canon_cnt.most_common(1)[0][0]
                rep = next(p for p in preds_k if canonicalize_math_latex(p) == top_c)
                math_maj_flags.append(math_answers_equiv_v2(rep, gold_raw))
            else:
                math_maj_flags.append(False)
        math_ok = sum(1 for f in math_flags if f)
        math_v2_ok = sum(1 for f in math_v2_flags if f)
        math_pct = round(100.0 * math_ok / max(1, n_m), 2)
        math_v2_pct = round(100.0 * math_v2_ok / max(1, n_m), 2)
        total_math_gens = sum(1 for k in completed if k[0] == "math")
        math_avg_k_pct = round(100.0 * sum(math_per_item_ok) / max(1, total_math_gens), 2)
        math_maj_k_pct = round(100.0 * sum(1 for f in math_maj_flags if f) / max(1, n_m), 2)
        math_pass_k_pct = round(100.0 * sum(1 for c in math_per_item_ok if c > 0) / max(1, n_m), 2)

    # Grade MMLU-Pro STEM
    mmlu_leg_ok = mmlu_v2_ok = 0
    mmlu_leg_pct = mmlu_v2_pct = mmlu_avg_k_pct = mmlu_maj_k_pct = mmlu_pass_k_pct = 0.0
    mmlu_leg_flags: List[bool] = []
    mmlu_v2_flags: List[bool] = []
    mmlu_maj_flags: List[bool] = []
    mmlu_per_sample_ok: List[int] = [0] * k_exp
    mmlu_per_item_ok: List[int] = []
    if "mmlu" in present_tasks:
        mmlu_rows = list(benches.get("mmlu_pro_stem", []))
        mmlu_idxs = sorted({k[1] for k in completed if k[0] == "mmlu"})
        n_mm = len(mmlu_idxs)
        for idx in mmlu_idxs:
            gold = str(mmlu_rows[idx]["answer"]).strip().upper()
            preds_k_mm: List[str] = []
            item_ok = 0
            sids_present = sorted(k[2] for k in completed if k[0] == "mmlu" and k[1] == idx)
            for sid in sids_present:
                rec = completed[("mmlu", idx, sid)]
                c, r = rec["content"], rec["reasoning_content"]
                p_leg = _extract_mc_letter(c) or _extract_mc_letter(r)
                p_v2 = _extract_mc_letter_v2(c) or _extract_mc_letter_v2(r)
                ok_leg = bool(p_leg == gold)
                ok_v2 = bool(p_v2 == gold)
                if sid == 0:
                    mmlu_leg_flags.append(ok_leg)
                    mmlu_v2_flags.append(ok_v2)
                if ok_v2:
                    item_ok += 1
                    if 0 <= sid < k_exp:
                        mmlu_per_sample_ok[sid] += 1
                if p_v2:
                    preds_k_mm.append(p_v2)
            mmlu_per_item_ok.append(item_ok)
            if preds_k_mm:
                maj_letter = Counter(preds_k_mm).most_common(1)[0][0]
                mmlu_maj_flags.append(maj_letter == gold)
            else:
                mmlu_maj_flags.append(False)
        mmlu_leg_ok = sum(1 for f in mmlu_leg_flags if f)
        mmlu_v2_ok = sum(1 for f in mmlu_v2_flags if f)
        mmlu_leg_pct = round(100.0 * mmlu_leg_ok / max(1, n_mm), 2)
        mmlu_v2_pct = round(100.0 * mmlu_v2_ok / max(1, n_mm), 2)
        total_mm_gens = sum(1 for k in completed if k[0] == "mmlu")
        mmlu_avg_k_pct = round(100.0 * sum(mmlu_per_item_ok) / max(1, total_mm_gens), 2)
        mmlu_maj_k_pct = round(100.0 * sum(1 for f in mmlu_maj_flags if f) / max(1, n_mm), 2)
        mmlu_pass_k_pct = round(100.0 * sum(1 for c in mmlu_per_item_ok if c > 0) / max(1, n_mm), 2)

    # Grade HumanEval
    he_ok = 0
    he_pct = he_avg_k_pct = he_pass_k_pct = 0.0
    he_flags: List[bool] = []
    he_per_sample_ok: List[int] = [0] * k_exp
    he_per_item_ok: List[int] = []
    if "he" in present_tasks and grade_he:
        he_rows = list(benches.get("humaneval", []))
        he_keys = sorted((k for k in completed if k[0] == "he"), key=lambda x: (x[1], x[2]))
        he_args = [
            (he_rows[idx]["prompt"], completed[("he", idx, sid)]["content"], he_rows[idx]["test"], he_rows[idx]["entry_point"])
            for _, idx, sid in he_keys
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            he_all_flags = list(ex.map(lambda a: _grade_humaneval_one(*a), he_args))
        he_by_idx: Dict[int, List[Tuple[int, bool]]] = {}
        for (_, idx, sid), ok in zip(he_keys, he_all_flags):
            he_by_idx.setdefault(idx, []).append((sid, bool(ok)))
            if ok and 0 <= sid < k_exp:
                he_per_sample_ok[sid] += 1
        he_idxs = sorted(he_by_idx.keys())
        for idx in he_idxs:
            pairs = he_by_idx[idx]
            ok0 = next((ok for sid, ok in pairs if sid == 0), pairs[0][1])
            he_flags.append(ok0)
            he_per_item_ok.append(sum(1 for _, ok in pairs if ok))
        he_ok = sum(1 for f in he_flags if f)
        he_pct = round(100.0 * he_ok / max(1, len(he_idxs)), 2)
        he_avg_k_pct = round(100.0 * sum(1 for f in he_all_flags if f) / max(1, len(he_all_flags)), 2)
        he_pass_k_pct = round(100.0 * sum(1 for c in he_per_item_ok if c > 0) / max(1, len(he_idxs)), 2)

    # Grade Strict JSON
    strict_json_pct = fenced_json_pct = 0.0
    if "json" in present_tasks:
        json_rows = list(benches.get("json200", []))
        json_idxs = sorted({k[1] for k in completed if k[0] == "json"})
        jres = evaluate_json_schema_compliance(
            [completed[("json", idx, 0)]["content"] for idx in json_idxs],
            [json_rows[idx]["schema"] for idx in json_idxs],
        )
        strict_json_pct = round(100.0 * float(jres["strict_pass_rate"]), 2)
        fenced_json_pct = round(100.0 * float(jres["fenced_pass_rate"]), 2)

    # Per-task token, truncation & loop telemetry
    per_task_stats: Dict[str, Any] = {}
    total_crossed_2048 = 0
    total_truncs = 0
    for tk in present_tasks:
        recs_t = [r for r in ordered_recs if r["task"] == tk]
        cts = [int(r["completion_tokens"]) for r in recs_t]
        pts = [int(r["prompt_tokens"]) for r in recs_t]
        mx = task_max_tokens.get(tk, 8192)
        n_trunc = sum(1 for c in cts if c >= mx - 4)
        n_cross = sum(1 for p, c in zip(pts, cts) if (p + c) > 2048)
        total_crossed_2048 += n_cross
        total_truncs += n_trunc
        per_task_stats[tk] = {
            "n": len(recs_t),
            "max_tokens": mx,
            "n_truncated": n_trunc,
            "n_loops": per_task_loop_counts.get(tk, 0),
            "n_crossed_2048_ctx": n_cross,
            "mean_prompt_tokens": round(float(np.mean(pts)), 2) if pts else 0.0,
            "mean_tokens": round(float(np.mean(cts)), 2) if cts else 0.0,
            "p50_tokens": round(float(np.percentile(cts, 50)), 1) if cts else 0.0,
            "p90_tokens": round(float(np.percentile(cts, 90)), 1) if cts else 0.0,
            "p99_tokens": round(float(np.percentile(cts, 99)), 1) if cts else 0.0,
        }

    tot_comp_toks = sum(int(r["completion_tokens"]) for r in ordered_recs)
    active_3 = [x for tk, x in (("mmlu", mmlu_leg_pct), ("math", math_pct), ("he", he_pct)) if tk in present_tasks]
    active_3_v2 = [x for tk, x in (("mmlu", mmlu_v2_pct), ("math", math_v2_pct), ("he", he_pct)) if tk in present_tasks]
    active_3_avgk = [
        x for tk, x in (("mmlu", mmlu_avg_k_pct), ("math", math_avg_k_pct), ("he", he_avg_k_pct)) if tk in present_tasks
    ]
    macro_legacy = round(sum(active_3) / max(1, len(active_3)), 2)
    macro_v2 = round(sum(active_3_v2) / max(1, len(active_3_v2)), 2)
    macro_avg_k = round(sum(active_3_avgk) / max(1, len(active_3_avgk)), 2)

    base_meta = meta_summaries[0] if meta_summaries else {}
    summary: Dict[str, Any] = {
        "stage": "pooled_eval_v2_merged",
        "source_receipt_dirs": source_paths,
        "gguf": base_meta.get("gguf", ""),
        "bytes": base_meta.get("bytes"),
        "gib": base_meta.get("gib"),
        "task_max_tokens": task_max_tokens,
        "tasks": present_tasks,
        "seed_start": 0,
        "n_samples": k_exp,
        "sample_ids": list(range(k_exp)),
        "temperature": base_meta.get("temperature"),
        "top_p": base_meta.get("top_p"),
        "reasoning_effort": base_meta.get("reasoning_effort"),
        "n_total": n_total,
        "tot_completion_tokens": tot_comp_toks,
        "raw_responses_path": "",
        "legacy_comparable": {
            "math500_ok": math_ok,
            "math500_pct": math_pct,
            "mmlu_pro_stem_ok": mmlu_leg_ok,
            "mmlu_pro_stem_pct": mmlu_leg_pct,
            "humaneval_ok": he_ok,
            "humaneval_pct": he_pct,
            "strict_json_pct": strict_json_pct,
            "fenced_json_pct": fenced_json_pct,
            "loop_rate_legacy_pct": loop_rate_legacy_pct,
            "macro_3bench_pct": macro_legacy,
        },
        "strict_audit_v2": {
            "math500_v2_ok": math_v2_ok,
            "math500_v2_pct": math_v2_pct,
            "math500_legacy_vs_v2_delta_ok": math_v2_ok - math_ok,
            "math500_avg_k_pct": math_avg_k_pct,
            "math500_maj_k_pct": math_maj_k_pct,
            "math500_pass_k_pct": math_pass_k_pct,
            "mmlu_pro_stem_v2_ok": mmlu_v2_ok,
            "mmlu_pro_stem_v2_pct": mmlu_v2_pct,
            "mmlu_pro_stem_avg_k_pct": mmlu_avg_k_pct,
            "mmlu_pro_stem_maj_k_pct": mmlu_maj_k_pct,
            "mmlu_pro_stem_pass_k_pct": mmlu_pass_k_pct,
            "mmlu_legacy_vs_v2_delta_ok": mmlu_v2_ok - mmlu_leg_ok,
            "humaneval_ok": he_ok,
            "humaneval_pct": he_pct,
            "humaneval_avg_k_pct": he_avg_k_pct,
            "humaneval_pass_k_pct": he_pass_k_pct,
            "strict_json_pct": strict_json_pct,
            "fenced_json_pct": fenced_json_pct,
            "total_loops_full": full_loops,
            "total_truncs": total_truncs,
            "loop_rate_full_pct": loop_rate_full_pct,
            "loop_reasons_full": loop_reasons_full,
            "flagged_loops": flagged_loops,
            "n_crossed_2048_ctx": total_crossed_2048,
            "per_task_stats": per_task_stats,
            "macro_3bench_v2_pct": macro_v2,
            "macro_3bench_avg_k_pct": macro_avg_k,
        },
        "per_sample_breakdown": {
            "math_v2_ok": math_per_sample_ok,
            "mmlu_v2_ok": mmlu_per_sample_ok,
            "he_ok": he_per_sample_ok,
        },
        "per_item_ok_counts": {
            "math": math_per_item_ok,
            "mmlu": mmlu_per_item_ok,
            "he": he_per_item_ok,
        },
        "flags": {
            "math_flags": math_flags,
            "math_v2_flags": math_v2_flags,
            "math_maj_flags": math_maj_flags,
            "mmlu_legacy_flags": mmlu_leg_flags,
            "mmlu_v2_flags": mmlu_v2_flags,
            "mmlu_maj_flags": mmlu_maj_flags,
            "humaneval_flags": he_flags,
        },
    }

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        uid = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
        raw_out = out_p / "raw_responses.jsonl.gz"
        raw_tmp = out_p / f"{raw_out.name}.{uid}.tmp"
        with gzip.open(raw_tmp, "wt", encoding="utf-8") as gf:
            for rec in ordered_recs:
                gf.write(json.dumps(rec, ensure_ascii=False) + "\n")
        os.replace(raw_tmp, raw_out)
        summary["raw_responses_path"] = str(raw_out)
        sum_out = out_p / "pooled_eval_v2_summary.json"
        sum_tmp = out_p / f"{sum_out.name}.{uid}.tmp"
        sum_tmp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.replace(sum_tmp, sum_out)

    return summary
