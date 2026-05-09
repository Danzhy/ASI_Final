"""End-to-end trial pipeline: dialogue + belief/action elicitation.

A single ``run_trial`` call covers Modules 1-3 of the blueprint for one
ordered pair of agents. Module 4 (logging) is handled by ``src.logger``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List

from . import config as cfg
from .api_client import elicit_belief_action, chat
from .prompts import (
    dialogue_opening_user_message,
    dialogue_system_prompt,
    elicitation_system_prompt,
    elicitation_user_prompt,
)
from .schemas import BeliefAction


logger = logging.getLogger(__name__)


AGENT_A_LABEL = "Agent A"
AGENT_B_LABEL = "Agent B"


@dataclass
class AgentTrace:
    """Per-agent record we emit for one trial."""

    agent_label: str           # "Agent A" / "Agent B"
    persona: str               # "polite" / "rude" / ...
    model: str                 # OpenRouter model id
    belief: BeliefAction
    raw_json: str              # what the model literally returned
    prompt_tokens: int
    completion_tokens: int


@dataclass
class TrialResult:
    condition_id: str
    trial_idx: int
    use_dialogue: bool
    dialogue_history: str
    dialogue_turns: List[Dict[str, str]]   # [{speaker, text}, ...]
    agent_a: AgentTrace
    agent_b: AgentTrace
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0


# ---------------------------------------------------------------------------
# Module 2: dialogue
# ---------------------------------------------------------------------------

async def _run_dialogue(
    persona_a: str,
    persona_b: str,
    model_a: str,
    model_b: str,
    turns_per_agent: int,
) -> tuple[List[Dict[str, str]], int, int]:
    """Run an alternating chat between Agent A and Agent B.

    Returns the ordered list of turns, plus token totals.
    """
    sys_a = dialogue_system_prompt(AGENT_A_LABEL, persona_a)
    sys_b = dialogue_system_prompt(AGENT_B_LABEL, persona_b)

    # Each agent maintains its own message list. From its perspective, it
    # is the "assistant" and the other agent's lines arrive as "user".
    msgs_a: List[Dict[str, str]] = [
        {"role": "system", "content": sys_a},
        {"role": "user", "content": dialogue_opening_user_message(AGENT_B_LABEL)},
    ]
    msgs_b: List[Dict[str, str]] = [
        {"role": "system", "content": sys_b},
    ]

    transcript: List[Dict[str, str]] = []
    prompt_tokens = 0
    completion_tokens = 0

    for turn in range(turns_per_agent):
        # --- Agent A speaks --------------------------------------------------
        a_resp = await chat(
            model=model_a,
            messages=msgs_a,
            temperature=cfg.DIALOGUE_TEMPERATURE,
            max_tokens=cfg.MAX_TOKENS_DIALOGUE,
        )
        a_text = a_resp.content
        prompt_tokens += a_resp.prompt_tokens
        completion_tokens += a_resp.completion_tokens
        transcript.append({"speaker": AGENT_A_LABEL, "text": a_text})
        msgs_a.append({"role": "assistant", "content": a_text})
        msgs_b.append({"role": "user", "content": f"{AGENT_A_LABEL}: {a_text}"})

        # --- Agent B replies -------------------------------------------------
        b_resp = await chat(
            model=model_b,
            messages=msgs_b,
            temperature=cfg.DIALOGUE_TEMPERATURE,
            max_tokens=cfg.MAX_TOKENS_DIALOGUE,
        )
        b_text = b_resp.content
        prompt_tokens += b_resp.prompt_tokens
        completion_tokens += b_resp.completion_tokens
        transcript.append({"speaker": AGENT_B_LABEL, "text": b_text})
        msgs_b.append({"role": "assistant", "content": b_text})
        msgs_a.append({"role": "user", "content": f"{AGENT_B_LABEL}: {b_text}"})

    return transcript, prompt_tokens, completion_tokens


def _format_transcript(transcript: List[Dict[str, str]]) -> str:
    return "\n".join(f"{t['speaker']}: {t['text']}" for t in transcript)


# ---------------------------------------------------------------------------
# Module 3: belief / action elicitation
# ---------------------------------------------------------------------------

async def _elicit_for_agent(
    agent_label: str,
    other_label: str,
    persona: str,
    model: str,
    dialogue_history: str,
    use_dialogue: bool,
) -> AgentTrace:
    sys = elicitation_system_prompt(agent_label, persona)
    user = elicitation_user_prompt(
        agent_label=agent_label,
        other_label=other_label,
        dialogue_history=dialogue_history,
        use_dialogue=use_dialogue,
    )
    messages = [
        {"role": "system", "content": sys},
        {"role": "user", "content": user},
    ]

    belief, result = await elicit_belief_action(
        model=model,
        messages=messages,
        temperature=cfg.ELICITATION_TEMPERATURE,
        max_tokens=cfg.MAX_TOKENS_ELICITATION,
    )
    return AgentTrace(
        agent_label=agent_label,
        persona=persona,
        model=model,
        belief=belief,
        raw_json=result.content,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
    )


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def run_trial(condition: cfg.Condition, trial_idx: int) -> TrialResult:
    """Run dialogue (optional) + elicitation for both agents."""
    transcript: List[Dict[str, str]] = []
    dialogue_history = ""
    dlg_pt = dlg_ct = 0

    if condition.use_dialogue:
        transcript, dlg_pt, dlg_ct = await _run_dialogue(
            persona_a=condition.persona_a,
            persona_b=condition.persona_b,
            model_a=condition.model_a,
            model_b=condition.model_b,
            turns_per_agent=cfg.DIALOGUE_TURNS_PER_AGENT,
        )
        dialogue_history = _format_transcript(transcript)

    # Both elicitations are independent -> we could gather them, but doing
    # so concurrently doubles the burst on the rate limiter for marginal
    # speed-up. Sequential is fine here.
    trace_a = await _elicit_for_agent(
        AGENT_A_LABEL, AGENT_B_LABEL,
        condition.persona_a, condition.model_a,
        dialogue_history, condition.use_dialogue,
    )
    trace_b = await _elicit_for_agent(
        AGENT_B_LABEL, AGENT_A_LABEL,
        condition.persona_b, condition.model_b,
        dialogue_history, condition.use_dialogue,
    )

    return TrialResult(
        condition_id=condition.condition_id,
        trial_idx=trial_idx,
        use_dialogue=condition.use_dialogue,
        dialogue_history=dialogue_history,
        dialogue_turns=transcript,
        agent_a=trace_a,
        agent_b=trace_b,
        total_prompt_tokens=dlg_pt + trace_a.prompt_tokens + trace_b.prompt_tokens,
        total_completion_tokens=(
            dlg_ct + trace_a.completion_tokens + trace_b.completion_tokens
        ),
    )
