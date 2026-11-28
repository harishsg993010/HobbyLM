"""Security post-training data for HobbyLM, built from `ayshajavd/code-security-vulnerability-dataset`.

Two SFT tasks, both single-shot {prompt, completion} pairs so they feed the existing `ToolCallSFT`
loader (loss masked to the completion) and `training/train_tools.py` unchanged:

  DETECT (every row)   prompt     = "SYSTEM: <auditor>\nUSER: <instruction + code>\nASSISTANT:"
                       completion = ' {"vulnerable": true, "cwe": "CWE-119", "cwe_name": ..., "owasp": "A03: Injection"}'
  REPAIR (rows whose `code_fixed` is a real patch, not the prefix artefact the dataset often carries)
                       completion = the fixed source.

The dataset is ~89% safe (125,101 safe / 15,234 vulnerable in train), so `prep` also writes the
vulnerable rows to their own file — oversampling is then just repeating that path in the
comma-separated `--train` argument, which keeps every original row in play.

Code that does not fit the 2048-token context is head+tail truncated rather than dropped (DETECT), so
the full dataset is used; REPAIR examples that do not fit are skipped instead, since a truncated
"fix" would teach the model to emit truncated code.
"""
from __future__ import annotations

import json
import re

import tiktoken

ENC = tiktoken.get_encoding("gpt2")

# ---------------------------------------------------------------- label vocabulary

# The 28 CWEs that appear in the dataset (+ "safe"). Names are the official CWE titles; emitting them
# makes the model's verdict self-documenting instead of a bare ID.
CWE_NAMES = {
    "CWE-119": "Improper Restriction of Operations within the Bounds of a Memory Buffer",
    "CWE-20":  "Improper Input Validation",
    "CWE-787": "Out-of-bounds Write",
    "CWE-94":  "Improper Control of Generation of Code (Code Injection)",
    "CWE-125": "Out-of-bounds Read",
    "CWE-399": "Resource Management Errors",
    "CWE-476": "NULL Pointer Dereference",
    "CWE-89":  "Improper Neutralization of Special Elements used in an SQL Command (SQL Injection)",
    "CWE-200": "Exposure of Sensitive Information to an Unauthorized Actor",
    "CWE-264": "Permissions, Privileges, and Access Controls",
    "CWE-190": "Integer Overflow or Wraparound",
    "CWE-416": "Use After Free",
    "CWE-79":  "Improper Neutralization of Input During Web Page Generation (Cross-site Scripting)",
    "CWE-502": "Deserialization of Untrusted Data",
    "CWE-362": "Concurrent Execution using Shared Resource with Improper Synchronization (Race Condition)",
    "CWE-284": "Improper Access Control",
    "CWE-401": "Missing Release of Memory after Effective Lifetime",
    "CWE-78":  "Improper Neutralization of Special Elements used in an OS Command (OS Command Injection)",
    "CWE-310": "Cryptographic Issues",
    "CWE-22":  "Improper Limitation of a Pathname to a Restricted Directory (Path Traversal)",
    "CWE-330": "Use of Insufficiently Random Values",
    "CWE-269": "Improper Privilege Management",
    "CWE-601": "URL Redirection to Untrusted Site (Open Redirect)",
    "CWE-287": "Improper Authentication",
    "CWE-798": "Use of Hard-coded Credentials",
    "CWE-434": "Unrestricted Upload of File with Dangerous Type",
    "CWE-918": "Server-Side Request Forgery (SSRF)",
    "CWE-352": "Cross-Site Request Forgery (CSRF)",
}

OWASP_NAMES = {          # OWASP Top 10 (2021) — the dataset uses A01..A10 ids
    "A01": "Broken Access Control",
    "A02": "Cryptographic Failures",
    "A03": "Injection",
    "A04": "Insecure Design",
    "A05": "Security Misconfiguration",
    "A06": "Vulnerable and Outdated Components",
    "A07": "Identification and Authentication Failures",
    "A08": "Software and Data Integrity Failures",
    "A09": "Security Logging and Monitoring Failures",
    "A10": "Server-Side Request Forgery",
}

# The dataset spells some languages several ways (CPP/C++/Php/PHP/Javascript/JavaScript).
_LANG = {"cpp": "C++", "c++": "C++", "php": "PHP", "javascript": "JavaScript", "c#": "C#",
         "c": "C", "python": "Python", "java": "Java", "fortran": "Fortran", "ruby": "Ruby",
         "go": "Go", "swift": "Swift", "kotlin": "Kotlin", "unknown": "unknown"}
_FENCE = {"C": "c", "C++": "cpp", "Python": "python", "Java": "java", "JavaScript": "javascript",
          "PHP": "php", "Fortran": "fortran", "C#": "csharp", "Ruby": "ruby", "Go": "go",
          "Swift": "swift", "Kotlin": "kotlin", "unknown": ""}


def norm_lang(lang: str) -> str:
    return _LANG.get((lang or "unknown").strip().lower(), (lang or "unknown").strip())


def fence(lang: str) -> str:
    return _FENCE.get(lang, "")


# ---------------------------------------------------------------- prompt construction

DETECT_SYSTEM = (
    "You are a source-code security auditor. Given a code snippet, decide whether it contains a "
    "security vulnerability and reply with one JSON object: "
    '{"vulnerable": bool, "cwe": str, "cwe_name": str, "owasp": str}. Use "none" for safe code.')

# A few phrasings of the same ask, so the model does not overfit one wording.
DETECT_INSTR = [
    "Audit the code below for security vulnerabilities.",
    "Does the following code contain a security vulnerability? Classify it.",
    "Review this snippet and report any vulnerability, with its CWE and OWASP category.",
    "Perform a security review of the following code.",
    "Scan this code for vulnerabilities and give the CWE identifier and OWASP category.",
]

REPAIR_SYSTEM = (
    "You are a security engineer. Rewrite the given code so the vulnerability is fixed, changing as "
    "little else as possible. Output only the corrected code.")

CODE_BUDGET = 1750          # tokens of code allowed in a DETECT prompt (system+instruction+answer fit the rest)
REPAIR_BUDGET = 900         # per side (vulnerable code in, fixed code out) for a REPAIR example


CHARS_PER_TOKEN = 10        # generous upper bound for the char-space pre-slice below


def fit_code(code: str, budget: int = CODE_BUDGET, head_frac: float = 0.6):
    """Head+tail truncate `code` to `budget` tokens. Returns (text, n_tokens, truncated).

    GPT-2 BPE is quadratic in the length of a single whitespace-free "word", so handing tiktoken a
    240k-char minified/base64 blob (this dataset's longest row is 240,969 chars) costs minutes. We
    therefore pre-slice in CHARACTER space to a window ~10x the token budget — which can never drop a
    token the token-space truncation would have kept — and only then tokenize.
    """
    h_budget = int(budget * head_frac)
    t_budget = budget - h_budget
    cap = budget * CHARS_PER_TOKEN

    if len(code) <= cap:
        ids = ENC.encode_ordinary(code)
        if len(ids) <= budget:
            return code, len(ids), False
        head_ids, tail_ids = ids[:h_budget], ids[-t_budget:]
        marker = f"\n... [{len(ids) - budget} tokens omitted] ...\n"
    else:
        h_chars = int(cap * head_frac)
        head_ids = ENC.encode_ordinary(code[:h_chars])[:h_budget]
        tail_ids = ENC.encode_ordinary(code[-(cap - h_chars):])[-t_budget:]
        marker = f"\n... [{len(code) - cap} chars omitted] ...\n"

    text = ENC.decode(head_ids) + marker + ENC.decode(tail_ids)
    return text, budget + len(ENC.encode_ordinary(marker)), True


def _detect_prompt_body(body: str, lang: str, variant: int) -> str:
    user = (f"{DETECT_INSTR[variant % len(DETECT_INSTR)]}\nLanguage: {lang}\n\n"
            f"```{fence(lang)}\n{body}\n```")
    return f"SYSTEM: {DETECT_SYSTEM}\nUSER: {user}\nASSISTANT:"


_OVERHEAD: dict[tuple[str, int], int] = {}


def _prompt_overhead(lang: str, variant: int) -> int:
    """Tokens a DETECT prompt costs with an empty code body — cached per (language, variant) so prep
    never re-tokenizes the boilerplate (or the snippet) more than once."""
    k = (lang, variant % len(DETECT_INSTR))
    if k not in _OVERHEAD:
        _OVERHEAD[k] = len(ENC.encode_ordinary(_detect_prompt_body("", lang, variant)))
    return _OVERHEAD[k]


def detect_prompt(code: str, language: str, variant: int = 0, budget: int = CODE_BUDGET) -> str:
    """The DETECT prompt. Used identically by prep, eval and inference — import it, don't retype it."""
    lang = norm_lang(language)
    body, _, _ = fit_code(code, budget)
    return _detect_prompt_body(body, lang, variant)


def detect_completion(is_vuln: bool, cwe_id: str, owasp: str) -> str:
    cwe_id = (cwe_id or "").strip()
    if not is_vuln or cwe_id in ("", "safe"):
        obj = {"vulnerable": False, "cwe": "none", "cwe_name": "none", "owasp": "none"}
    else:
        ow = (owasp or "").strip()
        obj = {"vulnerable": True, "cwe": cwe_id,
               "cwe_name": CWE_NAMES.get(cwe_id, "Unknown Weakness"),
               "owasp": f"{ow}: {OWASP_NAMES[ow]}" if ow in OWASP_NAMES else "none"}
    return " " + json.dumps(obj)


def repair_prompt(code: str, language: str, cwe_id: str) -> str:
    lang = norm_lang(language)
    name = CWE_NAMES.get(cwe_id, "security")
    user = (f"The following {lang} code has a {cwe_id} ({name}) vulnerability. Return the fixed "
            f"version.\n\n```{fence(lang)}\n{code}\n```")
    return f"SYSTEM: {REPAIR_SYSTEM}\nUSER: {user}\nASSISTANT:"


def is_real_fix(code: str, fixed: str) -> bool:
    """Most `code_fixed` values in this dataset are empty or just the first line of `code` (a
    truncation artefact of how it was assembled). Keep only patches that look like whole functions."""
    c, f = (code or "").strip(), (fixed or "").strip()
    if len(f) < 80 or not c or f == c:
        return False
    if c.startswith(f):                       # prefix artefact, not a patch
        return False
    return len(f) >= 0.4 * len(c)


# ---------------------------------------------------------------- prep

def build_detect_example(code: str, language: str, variant: int, vuln: bool, cwe: str, owasp: str,
                         max_len: int = 2048, budget: int = CODE_BUDGET, **extra):
    """One DETECT training example, with the code body budgeted so prompt+answer always fit max_len.
    Shared by prep_detect and prep_hardneg so both produce byte-identical formatting."""
    lang = norm_lang(language)
    comp = detect_completion(vuln, cwe, owasp)
    # -20 leaves room for the "tokens omitted" marker fit_code splices in when it truncates
    room = max_len - _prompt_overhead(lang, variant) - len(ENC.encode_ordinary(comp)) - 20
    body, _, trunc = fit_code(code, min(budget, room))
    ex = {"prompt": _detect_prompt_body(body, lang, variant), "completion": comp,
          "vulnerable": vuln, "cwe": cwe or "safe", "owasp": owasp or "safe", "language": lang}
    ex.update(extra)
    return ex, trunc, room < budget


def prep_hardneg(rows, max_len: int = 2048, budget: int = CODE_BUDGET, start: int = 0):
    """Minimal-pair hard negatives. For every row carrying a genuine patch, emit BOTH detect
    examples: the vulnerable function labelled vulnerable, AND its patched twin labelled safe.

    This is the signal the first run was missing entirely — `code_fixed` was only ever used to build
    repair examples, so the model never saw a patched function labelled safe and learned to separate
    the pools on style rather than on the flaw (paired eval: 6.9% correct, 84.9% both-flagged).
    """
    out, stats = [], {"total": 0, "no_fix": 0, "pairs": 0}
    for i, r in enumerate(rows):
        stats["total"] += 1
        code, fixed = r.get("code") or "", r.get("code_fixed") or ""
        if not r.get("is_vulnerable") or not is_real_fix(code, fixed):
            stats["no_fix"] += 1
            continue
        lang = r.get("language", "unknown")
        cwe, owasp = r.get("cwe_id", "safe"), r.get("owasp", "safe")
        v, _, _ = build_detect_example(code, lang, start + i, True, cwe, owasp, max_len, budget,
                                       pair="vuln", source=r.get("source", ""))
        f, _, _ = build_detect_example(fixed, lang, start + i, False, "safe", "safe", max_len, budget,
                                       pair="fixed", source=r.get("source", ""))
        out += [v, f]
        stats["pairs"] += 1
    stats["kept"] = len(out)
    return out, stats


def prep_detect(rows, max_len: int = 2048, budget: int = CODE_BUDGET, start: int = 0):
    """rows (dicts from the HF dataset) -> DETECT examples. Every row is kept: over-long code is
    head+tail truncated rather than dropped. Gold fields ride along for the eval harness."""
    out, stats = [], {"total": 0, "vuln": 0, "truncated": 0, "over_len": 0, "skipped": 0, "kept": 0}
    for i, r in enumerate(rows):
        stats["total"] += 1
        code = r.get("code") or ""
        if not code.strip():
            stats["skipped"] += 1
            continue
        vuln = bool(r.get("is_vulnerable"))
        stats["vuln"] += int(vuln)
        lang = norm_lang(r.get("language", "unknown"))
        variant = start + i
        comp = detect_completion(vuln, r.get("cwe_id", "safe"), r.get("owasp", "safe"))
        # budget the code body so prompt + answer always fit max_len, in one tokenizer pass
        # -20 leaves room for the "tokens omitted" marker fit_code splices in when it truncates
        room = max_len - _prompt_overhead(lang, variant) - len(ENC.encode_ordinary(comp)) - 20
        body, _, trunc = fit_code(code, min(budget, room))
        stats["truncated"] += int(trunc)
        stats["over_len"] += int(room < budget)
        prompt = _detect_prompt_body(body, lang, variant)
        out.append({"prompt": prompt, "completion": comp, "vulnerable": vuln,
                    "cwe": (r.get("cwe_id") or "safe"), "owasp": (r.get("owasp") or "safe"),
                    "language": norm_lang(r.get("language", "unknown")),
                    "source": r.get("source", "")})
        stats["kept"] += 1
    return out, stats


def prep_repair(rows, max_len: int = 2048, budget: int = REPAIR_BUDGET):
    """rows -> REPAIR examples for the subset that carries a genuine `code_fixed` patch."""
    out, stats = [], {"total": 0, "no_fix": 0, "too_long": 0, "kept": 0}
    for r in rows:
        stats["total"] += 1
        code, fixed = r.get("code") or "", r.get("code_fixed") or ""
        if not r.get("is_vulnerable") or not is_real_fix(code, fixed):
            stats["no_fix"] += 1
            continue
        lang = norm_lang(r.get("language", "unknown"))
        if max(len(code), len(fixed)) > budget * CHARS_PER_TOKEN:
            stats["too_long"] += 1            # char-space guard: never BPE a huge blob (see fit_code)
            continue
        if (len(ENC.encode_ordinary(code)) > budget) or (len(ENC.encode_ordinary(fixed)) > budget):
            stats["too_long"] += 1            # a truncated "fix" would teach truncation — skip
            continue
        prompt = repair_prompt(code, lang, (r.get("cwe_id") or "CWE-unknown"))
        comp = f" ```{fence(lang)}\n{fixed.strip()}\n```"
        if len(ENC.encode_ordinary(prompt)) + len(ENC.encode_ordinary(comp)) + 1 > max_len:
            stats["too_long"] += 1
            continue
        out.append({"prompt": prompt, "completion": comp, "task": "repair",
                    "cwe": r.get("cwe_id"), "language": lang})
        stats["kept"] += 1
    return out, stats


# ---------------------------------------------------------------- eval

_FENCE_RE = re.compile(r"```[a-z#+]*\n(.*)\n```", re.S)


def code_from_prompt(prompt: str) -> str:
    """Pull the code body back out of a built DETECT prompt (for contamination checks)."""
    m = _FENCE_RE.search(prompt or "")
    return m.group(1) if m else ""


def code_key(code: str) -> str:
    """Whitespace-insensitive fingerprint, so reformatting doesn't hide an overlap."""
    import hashlib
    return hashlib.sha1("".join((code or "").split()).encode("utf-8", "ignore")).hexdigest()


def split_prompt(prompt: str):
    """Our flat 'SYSTEM: ..\nUSER: ..\nASSISTANT:' string -> (system, user) for a chat API. Lets an
    external model receive the same information in its own native message format, so a head-to-head
    isn't skewed by our decoder-only prompt convention."""
    body = prompt[len("SYSTEM: "):] if prompt.startswith("SYSTEM: ") else prompt
    sys_txt, _, rest = body.partition("\nUSER: ")
    user_txt, _, _ = rest.rpartition("\nASSISTANT:")
    return sys_txt.strip(), user_txt.strip()


_OBJ_RE = re.compile(r"\{.*?\}", re.S)
_VULN_RE = re.compile(r'"?vulnerable"?\s*:\s*(true|false)', re.I)
_CWE_RE = re.compile(r"(CWE-\d+)", re.I)
_OWASP_RE = re.compile(r"\b(A\d{2})\b")


def parse_verdict(text: str) -> dict:
    """Lenient parse of a generated DETECT answer -> {ok, vulnerable, cwe, owasp}."""
    out = {"ok": False, "vulnerable": None, "cwe": "none", "owasp": "none"}
    m = _OBJ_RE.search(text or "")
    if m:
        try:
            o = json.loads(m.group(0))
            out["ok"] = True
            v = o.get("vulnerable")
            out["vulnerable"] = bool(v) if isinstance(v, bool) else (str(v).lower() == "true")
            out["cwe"] = str(o.get("cwe", "none")).strip()
            ow = str(o.get("owasp", "none")).strip()          # "A03: Injection" -> "A03", "none" -> "none"
            out["owasp"] = ow[:3] if _OWASP_RE.match(ow) else "none"
            return out
        except Exception:
            pass
    m = _VULN_RE.search(text or "")           # not valid JSON — recover what we can
    if m:
        out["vulnerable"] = m.group(1).lower() == "true"
    c = _CWE_RE.search(text or "")
    if c:
        out["cwe"] = c.group(1).upper()
        if out["vulnerable"] is None:
            out["vulnerable"] = True
    o = _OWASP_RE.search(text or "")
    if o:
        out["owasp"] = o.group(1)
    return out


# --- calibrated scoring -------------------------------------------------------
# Rather than generating the verdict, force the completion up to `{"vulnerable":` and read the
# distribution over the two possible next tokens. One forward pass instead of ~40, and it yields a
# continuous score (not just an argmax) so the precision/recall operating point becomes tunable.
VERDICT_PREFIX = ' {"vulnerable":'
TRUE_ID = ENC.encode_ordinary(" true")[0]        # 2081
FALSE_ID = ENC.encode_ordinary(" false")[0]      # 3991


def score_curve(labels: list[bool], scores: list[float],
                targets: tuple = (0.80, 0.85, 0.90, 0.95)) -> dict:
    """Threshold-free quality (ROC AUC, average precision) + the operating points you'd actually ship.
    Pure Python: 17k points sort fine and it keeps the eval image dependency-free."""
    n = len(labels)
    P = sum(1 for l in labels if l)
    N = n - P
    if not P or not N:
        return {"auc": float("nan"), "ap": float("nan"), "operating_points": [], "best_f1": None}

    # ROC AUC by the Mann-Whitney rank statistic, with average ranks for ties
    asc = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[asc[j + 1]] == scores[asc[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[asc[k]] = avg
        i = j + 1
    rank_pos = sum(ranks[i] for i in range(n) if labels[i])
    auc = (rank_pos - P * (P + 1) / 2.0) / (P * N)

    # sweep thresholds high->low, accumulating the PR curve and average precision
    order = sorted(range(n), key=lambda i: -scores[i])
    tp = fp = 0
    ap = 0.0
    curve, best = [], None
    for i in order:
        if labels[i]:
            tp += 1
        else:
            fp += 1
        prec = tp / (tp + fp)
        rec = tp / P
        if labels[i]:
            ap += prec                       # interpolation-free AP (precision at each positive)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        curve.append((scores[i], prec, rec, f1))
        if best is None or f1 > best[3]:
            best = (scores[i], prec, rec, f1)
    ap /= P
    assert best is not None                  # guaranteed: P>0 and N>0 means the sweep ran

    ops = []
    for t in targets:                        # highest-recall threshold that still hits precision >= t
        hit = max((c for c in curve if c[1] >= t), key=lambda c: c[2], default=None)
        if hit:
            ops.append({"target_precision": t, "threshold": hit[0], "precision": hit[1],
                        "recall": hit[2], "f1": hit[3]})
    return {"auc": auc, "ap": ap, "n_pos": P, "n_neg": N,
            "best_f1": {"threshold": best[0], "precision": best[1], "recall": best[2], "f1": best[3]},
            "operating_points": ops}


def paired_metrics(p_vuln: list[float], p_fixed: list[float], thr: float = 0.5) -> dict:
    """PrimeVul-style paired evaluation. Each pair is a vulnerable function and its PATCHED twin, so
    a model that has actually learned the flaw must flip its verdict; one that has learned what
    vulnerable-looking code looks like will answer the same for both.

      P-C  correct  : vulnerable flagged, fixed cleared   <- the only good outcome
      P-V  over-flag: both flagged vulnerable
      P-B  blind    : both cleared
      P-R  reversed : verdicts inverted
    """
    pc = pv = pb = pr = 0
    for a, b in zip(p_vuln, p_fixed):
        va, vb = a >= thr, b >= thr
        if va and not vb:
            pc += 1
        elif va and vb:
            pv += 1
        elif not va and not vb:
            pb += 1
        else:
            pr += 1
    n = max(len(p_vuln), 1)

    # The decisive diagnostic: WITHIN each pair, does the vulnerable twin outscore the patched one?
    # This is threshold-free. If it is ~50% the model carries no flaw-specific signal at all and no
    # inference-time trick can recover one. If it is well above 50% the signal exists but absolute
    # thresholding throws it away, and relative (diff-based) scoring works with no retraining.
    wins = sum(1 for a, b in zip(p_vuln, p_fixed) if a > b)
    ties = sum(1 for a, b in zip(p_vuln, p_fixed) if a == b)
    deltas = sorted(a - b for a, b in zip(p_vuln, p_fixed))
    mean_d = sum(deltas) / n
    med_d = deltas[n // 2] if deltas else 0.0

    return {"n_pairs": len(p_vuln), "pair_correct": pc / n, "pair_over_flag": pv / n,
            "pair_blind": pb / n, "pair_reversed": pr / n,
            "counts": {"P-C": pc, "P-V": pv, "P-B": pb, "P-R": pr},
            "vuln_half_recall": sum(1 for a in p_vuln if a >= thr) / n,
            "fixed_half_specificity": sum(1 for b in p_fixed if b < thr) / n,
            "pairwise_rank_acc": (wins + 0.5 * ties) / n,
            "ties": ties, "mean_delta": mean_d, "median_delta": med_d}


def score_security(golds: list[dict], preds: list[str]) -> dict:
    """Detection P/R/F1 + CWE / OWASP accuracy over generated verdicts."""
    tp = fp = fn = tn = ok = 0
    cwe_hit = cwe_n = ow_hit = ow_n = 0
    per_cwe: dict[str, list[int]] = {}
    for g, text in zip(golds, preds):
        p = parse_verdict(text)
        ok += int(p["ok"])
        gv, pv = bool(g["vulnerable"]), bool(p["vulnerable"])
        if gv and pv:
            tp += 1
        elif gv and not pv:
            fn += 1
        elif not gv and pv:
            fp += 1
        else:
            tn += 1
        if gv:                                 # CWE / OWASP are only defined for vulnerable rows
            cwe_n += 1
            hit = int(p["cwe"].upper() == str(g["cwe"]).upper())
            cwe_hit += hit
            ow_n += 1
            ow_hit += int(p["owasp"][:3].upper() == str(g["owasp"])[:3].upper())
            b = per_cwe.setdefault(str(g["cwe"]), [0, 0, 0])   # [n, detected, cwe-correct]
            b[0] += 1; b[1] += int(pv); b[2] += hit
    n = max(len(golds), 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    return {
        "num_samples": len(golds),
        "json_parse_rate": ok / n,
        "accuracy": (tp + tn) / n,
        "balanced_accuracy": 0.5 * (rec + spec),
        "precision": prec,
        "recall": rec,
        "specificity": spec,
        "f1": 2 * prec * rec / max(prec + rec, 1e-9),
        "cwe_acc": cwe_hit / max(cwe_n, 1),
        "owasp_acc": ow_hit / max(ow_n, 1),
        "counts": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "per_cwe": {k: {"n": v[0], "detected": v[1] / max(v[0], 1), "cwe_acc": v[2] / max(v[0], 1)}
                    for k, v in sorted(per_cwe.items(), key=lambda x: -x[1][0])},
    }
