"""
agents/llm_utils.py

Shared robust call for the four debater agents. MODEL_NAME (the debaters' model)
is a reasoning model: it spends hidden `reasoning_content` tokens before writing
the visible answer, and that reasoning length is stochastic (temperature > 0).
On a rare long-reasoning sample -- or a transient endpoint hiccup -- the visible
`content` can come back None/empty. Previously that None propagated into
debate_graph (`response[:150]`) and crashed the ENTIRE debate on a single bad
call. This helper guards against that: it retries on empty content, bumping the
token budget each attempt so an overflow-caused truncation has more room the next
time, and never returns None.

It also guards a THIRD failure mode seen in real debates: a runaway repetition
loop, where the model collapses into pasting the same paragraph dozens of times
until it fills the whole token budget (transcript turn #44, immigration run
2026-07-30). That output is non-empty, so the empty-check let it through and it
wrecked the transcript. We now detect the loop, RESAMPLE (a fresh sample almost
never repeats the same way) WITHOUT enlarging the budget -- a bigger budget just
gives the loop more room -- and, if every attempt still loops, salvage the first
clean pass rather than returning the garbage or crashing.
"""

import re
import time

from config.settings import MODEL_NAME, TEMPERATURE, MAX_NEW_TOKENS

_CONSTRAINT = (
    "\n\n[CONSTRAINT: Start directly with substantive argument. "
    "No thank-you phrases or generic pleasantries.]"
)

# Each retry adds this many tokens, so a truncation caused by an unusually long
# hidden-reasoning phase gets more headroom on the next attempt.
_RETRY_TOKEN_BUMP = 1500

# --- runaway-repetition detection (word-level shingling, boundary-independent
# so it survives the model's odd spacing like "pay.**REVISE.**") ---
_SHINGLE = 8              # window size in words for a "shingle"
_MIN_WORDS_TO_JUDGE = 40  # too-short outputs can't be a pathological loop; skip the check
# A healthy 80-120 word turn has a unique-shingle ratio near 1.0. Repetition
# glitches come in two flavours: the catastrophic loop (a block pasted ~30x ->
# ratio ~0.03) AND the far more common DOUBLING (the whole turn pasted exactly
# twice -> ratio ~0.54, seen in turns #4/#16/#30 of the 615ec865 run). An early
# 0.35 threshold caught only the loop and let doublings through. 0.60 catches
# both -- it sits comfortably above a doubling (~0.54) yet far below any
# legitimate turn (~0.9-1.0), so false positives remain effectively impossible.
_UNIQUE_SHINGLE_THRESHOLD = 0.60


def _shingles(words: list) -> list:
    """Lowercased overlapping n-grams of length _SHINGLE over `words`."""
    return [
        " ".join(w.lower() for w in words[i : i + _SHINGLE])
        for i in range(len(words) - _SHINGLE + 1)
    ]


def _is_runaway_repetition(text: str) -> bool:
    """True when the text has collapsed into a repetition loop -- measured by an
    unusually low fraction of UNIQUE word-shingles. Independent of sentence
    punctuation, so it catches loops even when the model omits spaces around its
    markers."""
    words = re.findall(r"\S+", text)
    if len(words) < _MIN_WORDS_TO_JUDGE:
        return False
    shingles = _shingles(words)
    if not shingles:
        return False
    unique_ratio = len(set(shingles)) / len(shingles)
    return unique_ratio < _UNIQUE_SHINGLE_THRESHOLD


def _dedupe_runaway(text: str) -> str:
    """Salvage a looping response by keeping only its first clean pass: walk the
    shingles and cut at the first point the content loops back on itself (a
    shingle already seen). Falls back to the first 200 words if that cut would
    leave too little to be a real turn."""
    words = re.findall(r"\S+", text)
    if len(words) < _SHINGLE * 2:
        return text.strip()
    seen = set()
    cut = len(words)
    for i in range(len(words) - _SHINGLE + 1):
        sh = " ".join(w.lower() for w in words[i : i + _SHINGLE])
        if sh in seen:
            cut = i  # the loop restarts here -> everything before it is the clean pass
            break
        seen.add(sh)
    if cut < 30:  # implausibly short -> don't over-trim; keep a sane prefix instead
        cut = min(200, len(words))
    return " ".join(words[:cut]).strip()


def _retry_delay(err, attempt: int, base: float = 2.0, cap: float = 45.0) -> float:
    """Seconds to wait before retrying. Honors a 429 `Retry-After` header when
    present, else exponential backoff; rate-limit errors get a longer floor so we
    ride out the shared endpoint's per-key rate-limit window instead of crashing."""
    try:
        ra = err.response.headers.get("retry-after")
        if ra:
            return min(float(ra), cap)
    except Exception:
        pass
    msg = str(err).lower()
    if "429" in msg or "ratelimit" in msg or "rate limit" in msg:
        return min(max(base * (2 ** attempt), 8.0), cap)
    return min(base * (attempt + 1), cap)


def guarded_debater_call(client, system_prompt: str, user_message: str, retries: int = 6) -> str:
    """Calls the debater model and returns clean, non-empty content, robust
    against the three ways the shared ScaDS endpoint / reasoning model fails
    mid-debate:
      1. an empty/None response (a long hidden-reasoning sample truncated the
         answer) -- retried with a LARGER token budget each time;
      2. a runaway repetition loop (non-empty but the same block pasted over and
         over) -- RESAMPLED without enlarging the budget, then salvaged to its
         first clean pass if every attempt still loops;
      3. a transient API exception (e.g. a 500 / "Connection error." from the
         flaky endpoint) -- retried with a short backoff.
    Any of these on a single turn would otherwise corrupt or take down the whole
    debate, which matters a lot over the ~20+ calls in one run. Raises only if
    every attempt fails with no salvageable output."""
    constrained_message = user_message + _CONSTRAINT
    last_err = None
    empty_bumps = 0          # only empty/truncated responses justify a bigger budget
    last_runaway = None      # remember a loop so we can salvage it if all retries loop

    for attempt in range(retries):
        budget = MAX_NEW_TOKENS + empty_bumps * _RETRY_TOKEN_BUMP
        try:
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": constrained_message},
                ],
                max_tokens=budget,
                temperature=TEMPERATURE,
            )
            content = response.choices[0].message.content
            if not (content and content.strip()):
                empty_bumps += 1
                print(
                    f"⚠️ Empty debater response (attempt {attempt + 1}/{retries}, budget {budget}); "
                    f"retrying with a larger token budget..."
                )
                continue
            if _is_runaway_repetition(content):
                last_runaway = content
                # Do NOT bump the budget -- more room only feeds the loop. Just
                # draw a fresh sample (temperature > 0 makes another loop unlikely).
                print(
                    f"⚠️ Runaway repetition detected (attempt {attempt + 1}/{retries}); resampling..."
                )
                continue
            return content
        except Exception as e:  # transient endpoint error (500 / connection / 429) -> back off and retry
            last_err = e
            wait = _retry_delay(e, attempt)
            print(
                f"⚠️ Debater API error (attempt {attempt + 1}/{retries}): {str(e)[:120]}; "
                f"retrying in {wait:.0f}s..."
            )
            time.sleep(wait)

    # Every attempt failed. If at least one produced a (looping) answer, salvage
    # its first clean pass rather than crash the debate over a repetition glitch.
    if last_runaway is not None:
        salvaged = _dedupe_runaway(last_runaway)
        print("⚠️ Still looping after all attempts; returning de-duplicated first pass.")
        return salvaged

    raise RuntimeError(
        f"Debater model failed after {retries} attempts "
        f"(last error: {str(last_err)[:160] if last_err else 'empty content'})."
    )
