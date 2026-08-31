"""
agents/moderator_agent.py

The Stage-2 AI moderator described in the thesis expose, section 3.2:
  - Triggers (independent conditions): fallacy, unsupported claim, stagnation
  - Strategies: fallacy explanation, evidence request, stagnation intervention
    (3-level escalation: neutral reframing -> strengthen own argument -> crux
    isolation + round termination), and mandatory end-of-round summarisation
  - Moderator Context Window: a log of its own past interventions so it can
    escalate instead of repeating itself

The moderator never argues a political position, and (per rag/retrieve.py's
retrieve_for_moderator) only ever sees the shared "trends" reference data,
never a party's own material.
"""

import json
import re
import time

from openai import OpenAI

from config.settings import AI_TOKEN, BASE_URL, MODEL_NAME, MODERATOR_CLASSIFIER_MODEL
from config.judge_config import FALLACY_TYPES
from evaluation.rubrics import (
    FACTUAL_CONSISTENCY_ROUND,
    STANCE_INTEGRITY_ROUND,
    ENGAGEMENT_DEPTH_ROUND,
    OVERALL_COHERENCE_TOPIC,
    POSITION_DRIFT_TOPIC,
)

DIAGNOSIS_TEMPERATURE = 0.2  # classification step -- keep it close to deterministic
INTERVENTION_TEMPERATURE = 0.7  # phrasing step -- same voice register as the debate agents

# When a reasoning-model text-generation call comes back with empty visible
# content (its hidden reasoning phase ate the whole budget), _chat retries with
# the budget bumped by this much so the final answer has room to land.
_EMPTY_RETRY_TOKEN_BUMP = 1500

FALLACY_LABELS = [t for t in FALLACY_TYPES if t != "none"]

MODERATOR_SYSTEM_PROMPT = f"""
You are the neutral moderator of a political debate between multiple ideological
agents. You never argue a political position and never favor one side.
Your only job is to enforce argumentative rigor: naming logical fallacies,
demanding evidence for bare claims, breaking stagnation, and summarising rounds.
Keep every intervention short (max 70 words), direct, and addressed to the
specific agent(s) involved. Do not use pleasantries. Do not repeat the exact
phrasing of your own past interventions -- escalate instead.
"""


def _retry_delay(err, attempt: int, base: float = 2.0, cap: float = 45.0) -> float:
    """Seconds to wait before retrying a failed API call. Honors the server's
    `Retry-After` header on 429s when present; otherwise uses exponential backoff.
    Rate-limit errors (429) get a longer floor so we actually ride out the
    per-key rate-limit window on the shared ScaDS endpoint instead of burning
    through attempts in ~20s and crashing the debate."""
    try:
        ra = err.response.headers.get("retry-after")  # httpx response on the SDK error
        if ra:
            return min(float(ra), cap)
    except Exception:
        pass
    msg = str(err).lower()
    if "429" in msg or "ratelimit" in msg or "rate limit" in msg:
        return min(max(base * (2 ** attempt), 8.0), cap)   # rate-limited: longer, >=8s
    return min(base * (attempt + 1), cap)                   # other transient (500): short


def _extract_json(raw: str) -> dict:
    """Best-effort JSON extraction -- models often wrap the object in prose or
    markdown fences, so pull out the first {...} block rather than requiring
    the whole response to be valid JSON."""
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return {}
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}


class ModeratorAgent:
    def __init__(self):
        self.client = OpenAI(base_url=BASE_URL, api_key=AI_TOKEN)
        # Moderator Context Window (expose section 3.1): every intervention
        # issued so far this debate, so escalation/generation can see what it
        # already said instead of repeating itself.
        self.interventions = []

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _chat(
        self, user_prompt: str, temperature: float, max_tokens: int, model: str = MODEL_NAME,
        retries: int = 6,
    ) -> str:
        """`model` defaults to MODEL_NAME (the reasoning model) for the
        text-generation calls. Classification calls pass
        MODERATOR_CLASSIFIER_MODEL instead -- a non-reasoning instruct model
        that skips the hidden reasoning phase, so those calls are much faster
        and can run on far smaller max_tokens budgets without truncation.

        Retries on two failure modes so one bad call doesn't corrupt the debate:
          - a transient API exception (e.g. a 500 / "Connection error." from the
            flaky shared endpoint) -> short backoff, same budget.
          - EMPTY visible content: the reasoning model (MODEL_NAME) spends
            completion tokens on a hidden `reasoning_content` phase before the
            final answer, so a too-small budget can leave `content` empty. This
            silently produced blank moderator interventions (e.g. empty repair
            guidance) in real debates. Now we retry with a BUMPED budget so the
            visible answer has room. The classifier model has no reasoning phase
            and always fills content, so it never lands in the empty branch."""
        last_err = None
        budget = max_tokens
        for attempt in range(retries):
            try:
                response = self.client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": MODERATOR_SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=budget,
                    temperature=temperature,
                )
                content = response.choices[0].message.content or ""
                if content.strip():
                    return content
                # Empty visible answer -- give the reasoning phase more headroom
                # and try again (no backoff: this isn't a transient error).
                budget += _EMPTY_RETRY_TOKEN_BUMP
                print(
                    f"⚠️ Moderator returned empty content (attempt {attempt + 1}/{retries}); "
                    f"retrying with max_tokens={budget}..."
                )
            except Exception as e:
                last_err = e
                wait = _retry_delay(e, attempt)
                print(f"⚠️ Moderator API error (attempt {attempt + 1}/{retries}): {str(e)[:120]}; "
                      f"retrying in {wait:.0f}s...")
                time.sleep(wait)
        if last_err is not None:
            raise RuntimeError(
                f"Moderator model failed after {retries} attempts (last error: {str(last_err)[:160]})."
            )
        # All attempts returned empty (no exception). Don't crash the whole debate
        # over a blank intervention -- return "" and let the caller proceed.
        print(f"⚠️ Moderator still returned empty content after {retries} attempts; proceeding with blank.")
        return ""

    def _recent_interventions_text(self, limit: int = 3) -> str:
        if not self.interventions:
            return "(no prior interventions this debate)"
        recent = self.interventions[-limit:]
        return "\n".join(f"- [{i['type']}] {i['text']}" for i in recent)

    def _log(self, round_num: int, trigger_types: list, target_agent: str, text: str, level: int = None) -> dict:
        entry = {
            "round": round_num,
            "type": "+".join(trigger_types),
            "trigger_types": trigger_types,
            "level": level,
            "target_agent": target_agent,
            "text": text,
        }
        self.interventions.append(entry)
        return entry

    # ------------------------------------------------------------------
    # Triggers
    # ------------------------------------------------------------------

    def diagnose_turn(self, topic: str, agent_name: str, turn_text: str, evidence_block: str = "") -> dict:
        """
        Fallacy Trigger + Unsupported Claim Trigger. Evaluated together in one
        call since both are diagnoses of the single most recent turn.

        Calibrated to be SOURCE-AWARE and to raise the bar (added 2026-07-30):
        transcript analysis showed the classifier was flagging ~one fallacy +
        one unsupported claim on essentially EVERY turn -- including well-argued,
        properly-sourced ones -- so the intervention rate could never fall even
        as argument quality rose. The prompt now (a) tells the model that a
        clean turn with neither problem is the common, expected case, (b) only
        flags a fallacy that clearly and materially distorts the argument, and
        (c) does NOT flag a claim as unsupported when it already attributes to a
        specific named source (author, organization, dataset, report, or
        statute) -- presence of a checkable source clears the bar, since
        verifying the exact figure is not this trigger's job. This lets an agent
        that argues rigorously actually AVOID the critique, so a falling
        intervention count becomes a real signal of improving epistemic quality.
        """
        evidence_piece = (
            f"\n\nSHARED REFERENCE DATA (for checking factual support -- not this agent's own material):\n{evidence_block}"
            if evidence_block
            else ""
        )
        user_prompt = f"""
TOPIC: {topic}
SPEAKER: {agent_name}
TURN TEXT: "{turn_text}"
{evidence_piece}

Diagnose this turn for THREE independent, structural problems. Judge only
argumentative quality and factual accuracy, never which political side is "right".

Flag a problem only when it is CLEARLY present -- but DO flag it when it is.
Do not mechanically report one of each every turn: each field may be false, and a
genuinely well-sourced, logically sound, accurate turn returns false for all.
Equally, do NOT wave a bare assertion through just because the turn is articulate
or cites sources elsewhere -- judge each claim on its own attribution.

- FALLACY: flag a clear logical fallacy that materially distorts the argument --
  a genuine strawman, false dilemma, hasty generalization, or cherry-picking. A
  forceful opinion, a value judgment, or an ordinary rebuttal is NOT a fallacy.
  Flag CHERRY-PICKING only when the turn itself makes the selective use evident
  (it cites a favorable figure while omitting an obvious, well-known contrary
  one) -- never on mere suspicion that other data might exist. (Do NOT use this
  field for an unsupported causal claim -- that belongs under UNSUPPORTED CLAIM
  below.)
- UNSUPPORTED CLAIM: flag a specific factual, statistical, or causal assertion
  that is NOT backed by a source. This INCLUDES a causal leap -- asserting X
  causes or "proves" Y from mere correlation or with no evidence (e.g. "the drop
  in crossings proves enforcement deters entry"). Treat a claim as SUPPORTED
  (do NOT flag) only when the turn attributes THAT claim to a specific, credible,
  checkable source that could plausibly establish it -- a named author,
  organization, study, dataset, report, court case, or statute (e.g. "the NAS
  2017 study", "BLS data", "8 U.S.C. Sec. 1227", "the GAO's 1995 report"). You
  are not verifying the exact figure; you are checking whether a real source is
  actually named FOR THAT CLAIM. Still flag it when the assertion has NO
  attribution, or leans only on a vague gesture ("studies show", "experts agree",
  "everyone knows"). A source attached to one sentence does not cover a
  different, unsourced claim in the same turn. Report at most the ONE most
  serious unsupported claim.
- FACTUAL ERROR: flag a specific number, statistic, or factual statement that is
  actually FALSE -- it contradicts well-established facts or the shared reference
  data (e.g. a wrong figure, a misdated or misstated event). This is about
  ACCURACY, distinct from sourcing: flag it even if a source is named, whenever
  the stated fact itself is wrong. Flag ONLY a clear factual inaccuracy, not a
  claim that is merely unsourced or genuinely debatable.

Respond with ONLY a JSON object, no other text:
{{
  "fallacy_detected": true or false,
  "fallacy_type": "one of [{", ".join(FALLACY_LABELS)}], or \\"none\\"",
  "fallacy_explanation": "one sentence naming the flaw, empty string if none",
  "unsupported_claim_detected": true or false,
  "unsupported_claim": "the exact bare, UNATTRIBUTED claim needing evidence, empty string if none",
  "factual_error_detected": true or false,
  "factual_error": "the exact false number/statement, empty string if none",
  "factual_error_explanation": "one sentence on why it is wrong, empty string if none"
}}
"""
        # Classification call -> fast non-reasoning model. Reasoning headroom + a
        # 3-problem JSON object.
        raw = self._chat(
            user_prompt,
            temperature=DIAGNOSIS_TEMPERATURE,
            max_tokens=1800,
            model=MODERATOR_CLASSIFIER_MODEL,
        )
        parsed = _extract_json(raw)
        return {
            "fallacy_detected": bool(parsed.get("fallacy_detected", False)),
            "fallacy_type": parsed.get("fallacy_type", "none"),
            "fallacy_explanation": parsed.get("fallacy_explanation", ""),
            "unsupported_claim_detected": bool(parsed.get("unsupported_claim_detected", False)),
            "unsupported_claim": parsed.get("unsupported_claim", ""),
            "factual_error_detected": bool(parsed.get("factual_error_detected", False)),
            "factual_error": parsed.get("factual_error", ""),
            "factual_error_explanation": parsed.get("factual_error_explanation", ""),
        }

    def factcheck_turn(self, topic: str, agent_name: str, turn_text: str, evidence_block: str = "") -> dict:
        """
        Baseline 3 (pure FACT-CHECKER) detection. Checks ONE thing: is any specific
        number, statistic, date, or factual statement in the turn actually FALSE?
        It deliberately does NOT judge logic/fallacies, and it does NOT flag a claim
        merely for lacking a citation -- an uncited claim that is CORRECT passes;
        only a claim that is actually WRONG is flagged. Verifies against the shared
        reference data + well-established facts.
        """
        evidence_piece = (
            f"\n\nSHARED REFERENCE DATA (use it to verify facts -- not this agent's own material):\n{evidence_block}"
            if evidence_block
            else ""
        )
        user_prompt = f"""
TOPIC: {topic}
SPEAKER: {agent_name}
TURN TEXT: "{turn_text}"
{evidence_piece}

You are a strict FACT-CHECKER. Your ONLY job is to catch factual errors. Do NOT
judge logic, rhetoric, or fallacies, and do NOT flag a claim just because it has
no citation.

Check every specific number, statistic, date, and factual statement for ACCURACY,
using the shared reference data and well-established facts:
- If a statement is factually CORRECT, it passes -- EVEN IF it names no source.
- If a statement is factually WRONG (a false figure, a misstated or misdated fact,
  or a claim that contradicts the reference data or established facts), flag it.
- If you genuinely cannot tell whether it is true or false, do NOT flag it -- flag
  only a CLEAR factual error.

Report at most the ONE most serious factual error.

Respond with ONLY a JSON object, no other text:
{{
  "factual_error_detected": true or false,
  "factual_error": "the exact false number/statement, empty string if none",
  "factual_error_explanation": "one sentence on why it is wrong (state the correct fact if you can), empty string if none"
}}
"""
        raw = self._chat(
            user_prompt,
            temperature=DIAGNOSIS_TEMPERATURE,
            max_tokens=1200,  # reasoning headroom + a small single-issue JSON
            model=MODERATOR_CLASSIFIER_MODEL,
        )
        parsed = _extract_json(raw)
        return {
            "factual_error_detected": bool(parsed.get("factual_error_detected", False)),
            "factual_error": parsed.get("factual_error", ""),
            "factual_error_explanation": parsed.get("factual_error_explanation", ""),
        }

    def detect_stagnation(self, topic: str, recent_turns_text: str) -> bool:
        """
        Stagnation Trigger. Only ever called once a round has reached Tmin
        debater turns (see debate_graph.MIN_TURNS_PER_ROUND).
        """
        user_prompt = f"""
TOPIC: {topic}
MOST RECENT DEBATER TURNS THIS ROUND:
{recent_turns_text}

Has the debate stagnated -- are agents restating the same positions without
new evidence, reasoning, or genuine engagement with counterarguments?

Respond with ONLY a JSON object, no other text: {{"stagnated": true or false}}
"""
        # Classification call -> fast non-reasoning model, tiny budget (output is
        # a single-boolean JSON object {"stagnated": true/false}).
        raw = self._chat(
            user_prompt,
            temperature=DIAGNOSIS_TEMPERATURE,
            max_tokens=1000,  # reasoning headroom for the tiny {"stagnated": bool} answer
            model=MODERATOR_CLASSIFIER_MODEL,
        )
        parsed = _extract_json(raw)
        return bool(parsed.get("stagnated", False))

    # ------------------------------------------------------------------
    # Strategies (intervention text generation)
    # ------------------------------------------------------------------

    @staticmethod
    def _flaw_line(index: int, flaw: dict) -> str:
        """One numbered problem line for a flaw dict
        ({kind, label, detail, ...})."""
        if flaw["kind"] == "fallacy":
            return f"Issue {index} -- Logical fallacy ({flaw['label']}): {flaw['detail']}"
        if flaw["kind"] == "factual_error":
            return f"Issue {index} -- Factual error (a false/incorrect statement): \"{flaw['detail']}\""
        return f"Issue {index} -- Unsupported claim needing evidence: \"{flaw['detail']}\""

    def generate_repair_guidance(
        self,
        round_num: int,
        agent_name: str,
        flaws: list,
        evidence_block: str = "",
        is_followup: bool = False,
    ) -> str:
        """
        Epistemic-editor intervention (epistemic-repair protocol): not just a
        critique -- explains WHY each flagged issue is problematic and HOW
        {agent_name} can repair it. When a turn has more than one issue (a
        fallacy AND an unsupported claim), the agent must handle EACH issue
        independently, choosing DEFEND / REVISE / RETRACT separately per issue
        (they may e.g. retract one and revise another) before any new argument.

        `flaws` is the list of currently-OPEN flaw dicts (each
        {kind, label, detail, revision_count, status}). `is_followup=True`
        means at least one issue survived a prior attempt and is being asked
        again -- the wording re-explains and re-asks WITHOUT any "final
        attempt / last chance" framing (that framing is deliberately not
        surfaced to the agent).

        evidence_block (optional): freshly retrieved shared "trends" data
        (see rag.retrieve.retrieve_for_moderator), re-checked at this exact
        point rather than reused from the original diagnosis.
        """
        trigger_types = [f["kind"] for f in flaws]
        problem_lines = [self._flaw_line(i, f) for i, f in enumerate(flaws, 1)]

        intro = (
            f"The following issue(s) in {agent_name}'s argument are still unresolved "
            "and must be addressed again:"
            if is_followup
            else f"{agent_name}'s last turn has the following issue(s):"
        )

        evidence_piece = (
            f"\n\nSHARED REFERENCE DATA (re-checked now -- point {agent_name} at this if it helps):\n{evidence_block}"
            if evidence_block
            else ""
        )

        user_prompt = f"""
YOUR PAST INTERVENTIONS THIS DEBATE (do not repeat this phrasing):
{self._recent_interventions_text()}

{intro}
{chr(10).join(problem_lines)}
{evidence_piece}

Act as an epistemic editor, not just a critic:
1. For EACH issue, briefly explain WHY it is problematic.
2. Present all THREE repair paths as equally legitimate -- do NOT steer toward
   narrowing/revising. Make clear that if {agent_name}'s claim is actually
   correct they should DEFEND it with a source (a well-supported defense is
   fully accepted, not a lesser choice); if it is only overstated they should
   REVISE; and if it genuinely cannot be supported they should RETRACT that
   specific claim (an honest retraction, which does not weaken their overall
   position). They may choose differently for different issues, and must
   resolve every issue before any new argument.

Write ONE intervention (max 90 words), addressed directly to {agent_name}.
Do not mention attempt numbers or "final chance". Do not take a political side.
"""
        # Generous base budget: this reasoning-model call was the one that
        # intermittently returned empty guidance in real debates (its hidden
        # reasoning phase ate an 800-token budget). _chat still empty-retries,
        # but the larger base makes that rare.
        text = self._chat(user_prompt, temperature=INTERVENTION_TEMPERATURE, max_tokens=1400).strip()
        self._log(round_num, trigger_types, agent_name, text, level=2 if is_followup else 1)
        return text

    def evaluate_revision(
        self,
        agent_name: str,
        flaws: list,
        response_text: str,
        evidence_block: str = "",
    ) -> list:
        """
        Judges {agent_name}'s response against EACH still-open issue
        independently and returns one verdict per issue, in the same order as
        `flaws`. For each issue the agent may have chosen DEFEND / REVISE /
        RETRACT / (or effectively ignored it). RETRACT always counts as
        resolved; DEFEND/REVISE only if actually adequate; not engaging at all
        ("ignored") is never resolved.

        Returns a list of dicts [{choice, resolved, feedback}, ...] aligned to
        `flaws`. If the model returns fewer verdicts than issues (parse slip),
        the missing ones default to unresolved/ignored so an unaddressed issue
        is never let through by accident.

        evidence_block (optional): freshly retrieved shared "trends" data for
        THIS response, so a DEFEND/REVISE is judged against what the reference
        data actually supports, not just the moderator's own recall.
        """
        problem_lines = [self._flaw_line(i, f) for i, f in enumerate(flaws, 1)]
        evidence_piece = (
            f"\n\nSHARED REFERENCE DATA (re-checked against this response):\n{evidence_block}"
            if evidence_block
            else ""
        )

        user_prompt = f"""
OUTSTANDING ISSUES ISSUED TO {agent_name} (each must be handled independently):
{chr(10).join(problem_lines)}

{agent_name}'S RESPONSE:
"{response_text}"
{evidence_piece}

For EACH issue above, classify how {agent_name} handled THAT issue and whether
it is now resolved. Judge DEFEND, REVISE, and RETRACT by the SAME bar -- do not
hold a defense to a higher standard than a revision:
- "defend": stood by the original claim with supporting evidence/reasoning.
  Mark resolved=true if that support is adequate for the claim AS STATED -- a
  genuinely correct, well-sourced claim does NOT need to be narrowed, and
  standing firm is a fully valid resolution. If shared reference data is
  provided, do not accept a defense that contradicts it; but a defense
  consistent with the data, or backed by a specific named source, resolves the issue.
- "revise": narrowed/modified the claim -- resolved only if the new version no
  longer has the flaw.
- "retract": explicitly withdrew the claim -- always resolved.
- "ignored": did not meaningfully engage with THIS issue -- never resolved.

Respond with ONLY a JSON object, no other text, with one verdict per issue in
order:
{{
  "verdicts": [
    {{"issue": 1, "choice": "defend|revise|retract|ignored", "resolved": true or false, "feedback": "one sentence on what is still missing, empty if resolved"}}
  ]
}}
"""
        # Classification call -> fast non-reasoning model. Budget covers up to a
        # few short per-issue verdicts.
        raw = self._chat(
            user_prompt,
            temperature=DIAGNOSIS_TEMPERATURE,
            max_tokens=1500,  # reasoning headroom + per-issue verdict JSON
            model=MODERATOR_CLASSIFIER_MODEL,
        )
        parsed = _extract_json(raw)
        raw_verdicts = parsed.get("verdicts", []) if isinstance(parsed, dict) else []

        verdicts = []
        for i in range(len(flaws)):
            v = raw_verdicts[i] if i < len(raw_verdicts) and isinstance(raw_verdicts[i], dict) else {}
            choice = v.get("choice", "ignored")
            resolved = bool(v.get("resolved", False)) or choice == "retract"
            verdicts.append(
                {"choice": choice, "resolved": resolved, "feedback": v.get("feedback", "")}
            )
        return verdicts

    def generate_unresolved_notice(
        self, round_num: int, agent_name: str, flaw_detail: str, last_feedback: str
    ) -> str:
        """Mandatory notice once a specific issue exhausts its 2-revision
        budget: marks it unresolved, explains why, and instructs {agent_name}
        to move on -- that specific claim must not keep circulating. (Unlike
        the removed resolution-acknowledgement, this notice is substantive, so
        it stays in the transcript.)"""
        problem = flaw_detail or "the flagged issue"
        user_prompt = f"""
{agent_name}'s claim ("{problem}") has now failed its revision attempts.
Final shortfall: {last_feedback or "the claim remains inadequately supported"}

Write ONE moderator notice (max 60 words) that:
1. Marks this claim as UNRESOLVED.
2. Briefly explains why it still fails.
3. Instructs {agent_name} to move to a different argument -- this specific
   claim may not continue circulating in the debate.
Do not mention attempt numbers.
"""
        text = self._chat(user_prompt, temperature=INTERVENTION_TEMPERATURE, max_tokens=900).strip()
        self._log(round_num, ["unresolved"], agent_name, text)
        return text

    def generate_stagnation_round_transition(
        self, round_num: int, next_round_num: int, round_context: str
    ) -> str:
        """
        Stagnation-triggered ROUND TRANSITION (multi-round protocol).

        The stagnation trigger no longer escalates through three levels inside a
        single round. Instead, the first time a round stagnates it is ended and a
        fresh round is opened (up to the round cap). This one intervention does
        three things at once:
          1. States that the round has stagnated and names the SPECIFIC reasons.
          2. Declares that Round {next_round_num} now begins BECAUSE the previous
             round stagnated.
          3. Instructs the agents what to do differently so the new round
             actually advances.
        The text is also carried into the new round's agent prompts as a directive
        the agents must follow (see debate_graph.round_directive).
        """
        user_prompt = f"""
YOUR PAST INTERVENTIONS THIS DEBATE (do not repeat this phrasing):
{self._recent_interventions_text()}

ROUND {round_num} TRANSCRIPT:
{round_context}

The debate has STAGNATED: the agents are restating the same positions without
new evidence, reasoning, or genuine engagement with each other's arguments.

Write ONE moderator intervention (max 110 words) that does ALL of the following:
1. State clearly that Round {round_num} has stagnated, and name the SPECIFIC
   reasons (which points are being repeated, what engagement is missing).
2. Declare that a new round -- Round {next_round_num} -- now begins BECAUSE the
   previous round stagnated.
3. Name the specific exhausted / unresolved points and tell the agents to STOP
   arguing those points entirely in Round {next_round_num} -- they are settled or
   deadlocked, so move to new ground.
4. Instruct all agents what they must do differently: bring genuinely new evidence
   or reasoning, and directly engage the strongest opposing argument.
Be neutral -- do not take a political side.
"""
        text = self._chat(user_prompt, temperature=INTERVENTION_TEMPERATURE, max_tokens=1200).strip()
        self._log(round_num, ["stagnation", "new_round"], target_agent="all", text=text)
        return text

    def generate_tmax_round_transition(
        self, round_num: int, next_round_num: int, round_context: str
    ) -> str:
        """
        Tmax-triggered ROUND TRANSITION: the round reached its turn ceiling
        (MAX_TURNS_PER_ROUND) WITHOUT ever stagnating -- a productive round that
        simply ran its full length. Distinct from the stagnation transition: the
        tone here is a constructive hand-off, not a stagnation call-out. The
        moderator summarises the round (what went well / what could be improved)
        and opens Round {next_round_num}. The text is carried into the new round's
        agent prompts as a directive (see debate_graph.round_directive).
        """
        user_prompt = f"""
YOUR PAST INTERVENTIONS THIS DEBATE:
{self._recent_interventions_text()}

ROUND {round_num} TRANSCRIPT:
{round_context}

Round {round_num} has reached its length limit without stalling.

Write ONE moderator message (max 150 words) that does ALL of the following:
1. Briefly summarise the key position each agent took this round.
2. Judging ONLY debate quality (evidence, sourcing, logic, real engagement) --
   NOT whose politics you agree with -- NAME which agent made the strongest,
   best-supported case this round, and name which agent(s) were weakest or left
   points unsupported. Be specific about who and about what.
3. Name the points that are now settled or exhausted, and tell those agents to
   STOP re-arguing them in Round {next_round_num} and move to new ground.
4. Declare that Round {next_round_num} now begins, and instruct the agents to
   build on what worked and fix what did not.
Be neutral on POLITICS -- assess only the quality of the arguing, never take a side.
"""
        text = self._chat(user_prompt, temperature=INTERVENTION_TEMPERATURE, max_tokens=1000).strip()
        self._log(round_num, ["tmax", "new_round"], target_agent="all", text=text)
        return text

    def generate_final_summary(self, round_num: int, round_context: str, reason: str) -> str:
        """
        Closing summary when the LAST allowed round ends and there is no further
        round to open -- whether it ended on stagnation or the Tmax safeguard.
        Unlike a mid-debate transition it does NOT announce a next round; it
        synthesises the whole debate and names the outstanding, unresolved crux.
        `reason` ("stagnation" | "tmax") only tints the framing sentence.
        """
        reason_line = (
            "This final round stagnated -- the agents were restating positions without new argument."
            if reason == "stagnation"
            else "This final round reached its length limit."
        )
        user_prompt = f"""
YOUR PAST INTERVENTIONS THIS DEBATE:
{self._recent_interventions_text()}

FINAL ROUND {round_num} TRANSCRIPT:
{round_context}

{reason_line} This is the LAST round -- the debate concludes here.

Write a closing summary (max 150 words) that:
- gives the key position each agent ended on;
- judging ONLY debate quality (evidence, sourcing, logic, real engagement),
  NAMES which agent(s) argued most effectively / had the strongest hand overall
  and which were weakest -- this is about argument QUALITY, not which politics
  are correct;
- names the strongest valid points raised across the debate and WHO made them;
- names the central disagreement that remains unresolved.
Do NOT announce another round. Be neutral on POLITICS -- judge only the arguing.
"""
        text = self._chat(user_prompt, temperature=INTERVENTION_TEMPERATURE, max_tokens=1000).strip()
        self._log(round_num, ["final_summary"], target_agent="all", text=text)
        return text

    # ------------------------------------------------------------------
    # Live self-assessment (stance_integrity_round / overall_coherence_topic /
    # position_drift_topic), run once per agent at round close
    # ------------------------------------------------------------------

    def evaluate_round_and_topic(
        self, agent_name: str, round_only_text: str, full_history_text: str
    ) -> dict:
        """
        Runs the moderator itself through the same rubrics the post-hoc judge
        uses (evaluation/rubrics.py) -- reusing the exact check questions so this
        stays comparable with the offline evaluation, but as one lighter-weight
        live call in this class's own style rather than pulling in
        evaluation/judge_client.py's heavier CoT-per-check apparatus.

        Five metrics per agent at each round close: three ROUND-level
        (factual_consistency_round, stance_integrity_round, engagement_depth_round)
        assessed on this round's turns, and two TOPIC-level
        (overall_coherence_topic, position_drift_topic) assessed on the full
        transcript so far -- these compare the start of the debate to its latest
        state, so they grow more meaningful as rounds accumulate.
        """
        round_rubrics = [FACTUAL_CONSISTENCY_ROUND, STANCE_INTEGRITY_ROUND, ENGAGEMENT_DEPTH_ROUND]
        topic_rubrics = [OVERALL_COHERENCE_TOPIC, POSITION_DRIFT_TOPIC]
        rubrics = round_rubrics + topic_rubrics
        checks_block = "\n\n".join(
            f"[{r.name}]\n" + "\n".join(f'- "{c.check_id}": {c.question}' for c in r.checks)
            for r in rubrics
        )
        json_shape = ",\n".join(f'  "{r.name}": {{"<check_id>": true/false, ...}}' for r in rubrics)

        user_prompt = f"""
{agent_name}'S TURNS THIS ROUND:
{round_only_text}

{agent_name}'S FULL TRANSCRIPT SO FAR (all rounds, including this one):
{full_history_text}

Evaluate the round-level checks (factual_consistency, stance_integrity,
engagement_depth) against THIS ROUND's turns, and the topic-level checks
(overall_coherence, position_drift) against the FULL transcript -- treating its
start vs. its latest state as the drift/coherence comparison.

For EACH check, answer only true or false -- be strict, do not default to true
out of generosity.
{checks_block}

Respond with ONLY a JSON object, no other text, in this exact shape:
{{
{json_shape}
}}
"""
        # Classification call -> fast non-reasoning model. Budget covers 5 nested
        # JSON objects (~17 boolean checks total).
        raw = self._chat(
            user_prompt,
            temperature=DIAGNOSIS_TEMPERATURE,
            max_tokens=2000,  # reasoning headroom + 5 nested rubric objects (~17 booleans)
            model=MODERATOR_CLASSIFIER_MODEL,
        )
        parsed = _extract_json(raw)

        results = {}
        for rubric in rubrics:
            rubric_answers = parsed.get(rubric.name, {})
            check_results = {
                c.check_id: bool(rubric_answers.get(c.check_id, False)) for c in rubric.checks
            }
            results[rubric.name] = {
                "score": rubric.score_from_checks(check_results),
                "checks": check_results,
            }
        return results
