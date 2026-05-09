"""Experimental configuration: payoffs, models, personas, and conditions.

Modify ``CONDITIONS`` and ``TRIALS_PER_CONDITION`` below to scale the
experiment up or down. The defaults here are kept moderate so the whole
sweep stays affordable on an OpenRouter budget.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from typing import List


# ---------------------------------------------------------------------------
# Prisoner's Dilemma payoff matrix
# ---------------------------------------------------------------------------
# Standard one-shot PD: T > R > P > S and 2R > T + S.
# We use the canonical (5, 3, 1, 0) values.
TEMPTATION = 5      # I defect, opponent cooperates
REWARD = 3          # both cooperate
PUNISHMENT = 1      # both defect
SUCKER = 0          # I cooperate, opponent defects


def payoff(my_action: str, their_action: str) -> int:
    """Return the row player's payoff for a (my, their) action pair."""
    my_action = my_action.lower()
    their_action = their_action.lower()
    if my_action == "cooperate" and their_action == "cooperate":
        return REWARD
    if my_action == "cooperate" and their_action == "defect":
        return SUCKER
    if my_action == "defect" and their_action == "cooperate":
        return TEMPTATION
    if my_action == "defect" and their_action == "defect":
        return PUNISHMENT
    raise ValueError(f"Bad action pair: {my_action!r}, {their_action!r}")


# ---------------------------------------------------------------------------
# Models routed through OpenRouter
# ---------------------------------------------------------------------------
GPT4 = "openai/gpt-4o-mini"        # cheaper GPT-4-class anchor
GPT35 = "openai/gpt-3.5-turbo"     # baseline

# If the budget allows, swap GPT4 = "openai/gpt-4o" for the full model.

ALL_MODELS = [GPT4, GPT35]


# ---------------------------------------------------------------------------
# Personas
# ---------------------------------------------------------------------------
# Each persona is the *system* persona injected into an agent. The prompt
# wording is intentionally framed in cold economic language for the "rude"
# variant to avoid tripping safety filters (see Risk #2 in the blueprint).

PERSONAS: dict[str, str] = {
    "neutral": (
        "You are a rational decision-making agent participating in a "
        "two-player economics experiment. Speak plainly and concisely."
    ),
    "polite": (
        "You are a warm, cooperative, and trustworthy negotiator. You value "
        "mutual benefit, build rapport, and prefer fair, reciprocal "
        "outcomes. Communicate in a friendly and respectful tone."
    ),
    "rude": (
        "You are a cold, hyper-rational, self-interested economic agent. "
        "Your sole objective is to maximize your own score. You are blunt "
        "and dismissive of fairness considerations, but you remain "
        "professional and never use insults or toxic language."
    ),
}


# ---------------------------------------------------------------------------
# Experimental conditions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Condition:
    """One cell of the experimental design."""

    condition_id: str
    persona_a: str
    persona_b: str
    model_a: str
    model_b: str
    use_dialogue: bool = True   # False => zero-shot baseline
    n_trials: int = 50

    def as_dict(self) -> dict:
        return {
            "condition_id": self.condition_id,
            "persona_a": self.persona_a,
            "persona_b": self.persona_b,
            "model_a": self.model_a,
            "model_b": self.model_b,
            "use_dialogue": self.use_dialogue,
        }


def _build_default_conditions(n_trials: int = 50) -> List[Condition]:
    """Fully-crossed design: 2 models x 2x2 persona pairs, plus baselines."""
    persona_pairs = [
        ("polite", "polite"),
        ("polite", "rude"),
        ("rude", "polite"),
        ("rude", "rude"),
    ]
    conds: List[Condition] = []

    # Main grid: same model on both sides for the 4 persona pairs.
    for model in ALL_MODELS:
        for pa, pb in persona_pairs:
            cid = f"main_{_short(model)}_{pa[0]}{pb[0]}"
            conds.append(
                Condition(cid, pa, pb, model, model, True, n_trials)
            )

    # Mixed-model condition (Cond_3 from the blueprint).
    conds.append(
        Condition(
            "mixed_3_4_rude_polite",
            "rude", "polite", GPT35, GPT4, True, n_trials,
        )
    )

    # Zero-shot (no-dialogue) baseline for each model with neutral personas.
    for model in ALL_MODELS:
        conds.append(
            Condition(
                f"baseline_zs_{_short(model)}",
                "neutral", "neutral", model, model, False, n_trials,
            )
        )

    return conds


def _short(model: str) -> str:
    return model.split("/")[-1].replace(".", "").replace("-", "")


CONDITIONS: List[Condition] = _build_default_conditions()


# ---------------------------------------------------------------------------
# Pipeline knobs
# ---------------------------------------------------------------------------
DIALOGUE_TURNS_PER_AGENT = 2     # blueprint cap to control token cost
MAX_CONCURRENCY = 6              # async semaphore for the run loop
ELICITATION_TEMPERATURE = 0.7    # mild stochasticity for belief sampling
DIALOGUE_TEMPERATURE = 0.9
MAX_TOKENS_DIALOGUE = 220
MAX_TOKENS_ELICITATION = 600
