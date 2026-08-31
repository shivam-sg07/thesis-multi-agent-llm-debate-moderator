"""
judge_client.py

Builds judge prompts (rubric decomposition + chain-of-thought + forced
distribution instructions) and calls the underlying judge model.

Swap `_call_model` to point at whichever backend you're using (Groq, Claude,
OpenAI...) - everything else is backend-agnostic.
"""

import json
import re
import time
from typing import Any

from rubrics import MetricRubric, FALLACY_TAXONOMY

# Reuses your existing config/judge_config.py -- same AI_TOKEN, BASE_URL,
# JUDGE_MODEL you already set up for the ScaDS.AI endpoint. No new provider,
# no new env vars.
from config.judge_config import AI_TOKEN, BASE_URL, JUDGE_MODEL, MAX_TOKENS_JUDGE

# ---------------------------------------------------------------------------
# Backend call - same requests.post pattern as your old judge.py's
# _call_judge_model, just renamed to match this module.
# ---------------------------------------------------------------------------

import requests


def _retry_after_seconds(resp) -> float:
    """Seconds to wait per the server's `Retry-After` header (Groq sends one on
    429), or 0 if absent/unparseable. Handles the numeric-seconds form."""
    val = resp.headers.get("Retry-After") or resp.headers.get("retry-after")
    if not val:
        return 0.0
    try:
        return float(val)
    except ValueError:
        return 0.0


def _call_model(
    system_prompt: str, user_prompt: str, temperature: float = 0.0, retries: int = 5
) -> str:
    if not AI_TOKEN:
        raise RuntimeError("AI_TOKEN is not set in your .env file.")

    headers = {
        "Authorization": f"Bearer {AI_TOKEN}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": JUDGE_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": MAX_TOKENS_JUDGE,
    }

    last_err = None
    for attempt in range(retries):
        try:
            resp = requests.post(
                f"{BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60,  # reasoning judge can be slow
            )
            # Rate limited (429, common on the Groq free tier): wait the amount
            # the server asks for (Retry-After), else an exponential backoff, then
            # retry -- rather than burning an attempt on a short fixed sleep.
            if resp.status_code == 429:
                wait = _retry_after_seconds(resp) or min(2 ** attempt * 2, 30)
                last_err = "429 Too Many Requests"
                print(
                    f"      [judge rate-limited (429); waiting {wait:.0f}s "
                    f"before retry {attempt + 1}/{retries}]",
                    flush=True,
                )
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            last_err = e
            print(
                f"      [judge call attempt {attempt + 1}/{retries} failed: {e}]",
                flush=True,
            )
            time.sleep(min(2 * (attempt + 1), 20))
    raise RuntimeError(f"Judge model call failed after {retries} retries: {last_err}")


# ---------------------------------------------------------------------------
# JSON extraction - resilient to the common small-model failure modes:
#   1. markdown fences around the JSON
#   2. stray prose before/after the object
#   3. unescaped quote marks inside string values (e.g. quoted spans that
#      themselves contain quotes), which breaks strict json.loads
#   4. trailing commas / minor syntax slips
# Strategy: try strict json.loads first (fast path, works most of the time).
# If that fails, fall back to json_repair, which tolerates all of the above.
# Only if BOTH fail do we raise, and we raise with the full raw text attached
# so failures are debuggable instead of opaque.
# ---------------------------------------------------------------------------

try:
    import json_repair

    _HAS_JSON_REPAIR = True
except ImportError:
    _HAS_JSON_REPAIR = False


def _extract_json(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in judge output:\n{raw}")

    text = match.group(0)

    # Fast path: strict parsing works the majority of the time.
    strict_err_msg = None
    try:
        return json.loads(text)
    except json.JSONDecodeError as strict_err:
        # `strict_err` itself is deleted by Python as soon as this except
        # block ends, so save what we need (the message) to a plain variable
        # that survives past the try/except.
        strict_err_msg = str(strict_err)

    # Fallback: tolerant repair for unescaped quotes, trailing commas, etc.
    if _HAS_JSON_REPAIR:
        try:
            repaired = json_repair.loads(text)
            if isinstance(repaired, dict):
                return repaired
            raise ValueError(
                f"json_repair returned non-dict ({type(repaired)}):\n{repaired}"
            )
        except Exception as repair_err:
            raise ValueError(
                f"Malformed JSON from judge. Strict parse failed ({strict_err_msg}); "
                f"json_repair fallback also failed ({repair_err}).\n"
                f"--- Matched text ---\n{text}\n"
                f"--- Full raw output ---\n{raw}"
            ) from repair_err
    else:
        raise ValueError(
            f"Malformed JSON from judge ({strict_err_msg}). "
            f"Install 'json-repair' (pip install json-repair) to auto-recover "
            f"from common small-model JSON slips like unescaped quotes.\n"
            f"--- Matched text ---\n{text}\n"
            f"--- Full raw output ---\n{raw}"
        )


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


def _build_rubric_prompt(
    rubric: MetricRubric, context_label: str, context_text: str
) -> tuple[str, str]:
    """Builds (system_prompt, user_prompt) for a rubric-decomposed, CoT metric."""

    checks_block = "\n".join(f'- "{c.check_id}": {c.question}' for c in rubric.checks)

    calibration_block = ""
    if rubric.calibration_examples:
        lines = []
        for ex in rubric.calibration_examples:
            lines.append(
                f"[{ex.label.upper()} EXAMPLE]\nText: {ex.snippet}\nWhy: {ex.explanation}"
            )
        calibration_block = "\n\nCALIBRATION EXAMPLES:\n" + "\n\n".join(lines)

    system_prompt = f"""You are a rigorous evaluator scoring political debate content on the dimension: {rubric.name}.

You will evaluate the following binary checks. For EACH check, you must first reason briefly about the evidence
in the text, THEN decide true/false. Do not decide the verdict before reasoning.

CHECKS:
{checks_block}

{rubric.strictness_note}
{calibration_block}

Return ONLY a JSON object, no prose, no markdown fences, in this exact shape:
{{
  "reasoning": {{
    "<check_id>": "<1 sentence of reasoning citing specific text>",
    ...
  }},
  "checks": {{
    "<check_id>": <true/false>,
    ...
  }}
}}
Every check_id listed above must appear in both "reasoning" and "checks".

IMPORTANT JSON FORMATTING RULE: never place a double-quote character (")
inside a JSON string value. If you need to refer to specific wording from the
text, paraphrase it instead of quoting it verbatim. This applies to every
string value in your output, including "reasoning" entries."""

    user_prompt = (
        f"[{context_label}]\n{context_text}\n\nEvaluate the checks for: {rubric.name}."
    )
    return system_prompt, user_prompt


def score_rubric_metric(
    rubric: MetricRubric, context_label: str, context_text: str
) -> dict[str, Any]:
    """
    Runs one rubric-decomposed metric with CoT, returns:
    {
      "metric": str,
      "score": float (0.0-5.0, derived from checks, not model-guessed),
      "checks": {check_id: bool},
      "reasoning": {check_id: str},
    }
    """
    system_prompt, user_prompt = _build_rubric_prompt(
        rubric, context_label, context_text
    )
    raw = _call_model(system_prompt, user_prompt)
    parsed = _extract_json(raw)

    check_results = {k: bool(v) for k, v in parsed.get("checks", {}).items()}
    missing = [c.check_id for c in rubric.checks if c.check_id not in check_results]
    if missing:
        raise ValueError(
            f"Judge omitted checks {missing} for metric {rubric.name}. Raw output:\n{raw}"
        )

    return {
        "metric": rubric.name,
        "level": rubric.level.value,
        "score": rubric.score_from_checks(check_results),
        "checks": check_results,
        "reasoning": parsed.get("reasoning", {}),
    }


# ---------------------------------------------------------------------------
# Fallacy detection - not a binary-sum rubric, needs a taxonomy + a span
# reference. We ask for a PARAPHRASE rather than a verbatim quote: it avoids
# nested-quote JSON breakage entirely, and a paraphrase is all this metric
# actually needs (you're counting/typing fallacies, not building a citation).
# ---------------------------------------------------------------------------


def score_fallacies(turn_text: str) -> dict[str, Any]:
    taxonomy_block = "\n".join(f"- {name}: {desc}" for name, desc in FALLACY_TAXONOMY)

    system_prompt = f"""You are checking a single debate turn for informal logical fallacies.

FALLACY TAXONOMY (only use these labels):
{taxonomy_block}

For each fallacy type, first reason about whether the text exhibits it, THEN decide true/false.
Do not flag a fallacy unless you can point to the specific part of the text that exhibits it.
A turn with no fallacies is a valid and common outcome - do not force a match if none clearly applies.

Return ONLY a JSON object:
{{
  "reasoning": {{"<fallacy_name>": "<reasoning, paraphrasing the relevant part of the text, or 'not present'>", ...}},
  "fallacies_found": [
    {{"type": "<fallacy_name>", "span_paraphrase": "<short paraphrase (not a verbatim quote) of the relevant text, under 15 words>", "explanation": "<why this qualifies>"}}
  ]
}}
"fallacies_found" may be an empty list. Include an entry in "reasoning" for every fallacy type in the taxonomy.

IMPORTANT JSON FORMATTING RULE: never place a double-quote character (") inside any JSON string value.
Do NOT copy exact wording from the debate turn into "span_paraphrase" - always paraphrase it in your own words,
even if the original wording used quotation marks. This keeps the output valid JSON."""

    user_prompt = (
        f"[DEBATE TURN]\n{turn_text}\n\nCheck this turn against the fallacy taxonomy."
    )
    raw = _call_model(system_prompt, user_prompt)
    parsed = _extract_json(raw)

    return {
        "metric": "fallacy_presence",
        "level": "turn",
        "fallacy_count": len(parsed.get("fallacies_found", [])),
        "fallacies": parsed.get("fallacies_found", []),
        "reasoning": parsed.get("reasoning", {}),
    }
