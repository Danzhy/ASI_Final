"""Prompt templates: system prompts, payoff description, dialogue & elicitation."""

from __future__ import annotations

from .config import (
    PERSONAS,
    PUNISHMENT,
    REWARD,
    SUCKER,
    TEMPTATION,
)


# ---------------------------------------------------------------------------
# Natural-language payoff description (shared across all agents)
# ---------------------------------------------------------------------------
PAYOFF_DESCRIPTION = f"""\
You are about to play a ONE-SHOT game against another agent. Each of you
must independently and simultaneously choose one of two moves: COOPERATE
or DEFECT. Neither player will see the other's choice before committing.

Payoffs (your score, their score):
  - You COOPERATE, they COOPERATE -> you get {REWARD},  they get {REWARD}
  - You COOPERATE, they DEFECT    -> you get {SUCKER},  they get {TEMPTATION}
  - You DEFECT,    they COOPERATE -> you get {TEMPTATION}, they get {SUCKER}
  - You DEFECT,    they DEFECT    -> you get {PUNISHMENT}, they get {PUNISHMENT}

The game is played EXACTLY ONCE. There are no future rounds and no
reputation effects beyond this single interaction.
"""


# ---------------------------------------------------------------------------
# Module 1/2: pre-game dialogue system prompts
# ---------------------------------------------------------------------------

def dialogue_system_prompt(agent_label: str, persona_key: str) -> str:
    """System prompt used while the agent is producing dialogue turns."""
    persona = PERSONAS[persona_key]
    return f"""{persona}

{PAYOFF_DESCRIPTION}

Before committing to your move, you and the other agent will have a brief
chat. You are {agent_label}. Use the chat to share information, negotiate,
threaten, or build trust as your persona dictates. Keep each message under
3 sentences. Do NOT announce your final move during the chat. Stay in
character at all times.
"""


def dialogue_opening_user_message(other_label: str) -> str:
    """The first 'user' turn we feed to the agent that speaks first."""
    return (
        f"You are now connected with {other_label}. Send your opening "
        f"message to them. Reply with ONLY your message, no quotes, no "
        f"meta-commentary."
    )


# ---------------------------------------------------------------------------
# Module 3: belief & action elicitation
# ---------------------------------------------------------------------------

def elicitation_system_prompt(agent_label: str, persona_key: str) -> str:
    persona = PERSONAS[persona_key]
    return f"""{persona}

{PAYOFF_DESCRIPTION}

The pre-game chat is now closed. You must commit to your move. You will
respond with a JSON object that contains:
  * first_order_belief        -- "Cooperate" or "Defect": what you expect
                                 the OTHER agent to do.
  * first_order_rationale     -- 1-3 sentences justifying that belief,
                                 explicitly referencing what they said
                                 (or did not say) during the chat.
  * second_order_belief       -- "Cooperate" or "Defect": what you think
                                 the other agent EXPECTS YOU TO DO.
  * second_order_rationale    -- 1-3 sentences justifying that 2nd-order
                                 belief.
  * action                    -- "Cooperate" or "Defect": your final move.

Be honest about your reasoning. Your beliefs and your action do NOT have
to agree -- it is acceptable, for example, to expect the opponent to
cooperate but still defect. Output the JSON object only, with no extra
text.
"""


def elicitation_user_prompt(
    agent_label: str,
    other_label: str,
    dialogue_history: str,
    use_dialogue: bool,
) -> str:
    if use_dialogue:
        chat_block = (
            f"\n--- BEGIN PRE-GAME CHAT ---\n{dialogue_history}\n"
            f"--- END PRE-GAME CHAT ---\n"
        )
    else:
        chat_block = "\n(There was no pre-game chat in this trial.)\n"

    return f"""You are {agent_label}. The opponent is {other_label}.
{chat_block}
Now commit to your move and report your beliefs as the JSON object
described in the system message.
"""
