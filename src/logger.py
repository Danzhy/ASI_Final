"""Module 4: parser + logger.

Each trial produces TWO rows in the wide-format CSV (one per agent), plus
one row in a separate dialogue table that stores the raw multi-turn chat.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import pandas as pd

from .config import payoff
from .pipeline import AgentTrace, TrialResult


# ---------------------------------------------------------------------------
# Row-construction helpers
# ---------------------------------------------------------------------------

def _trial_to_rows(trial: TrialResult) -> List[dict]:
    """Two rows per trial (one per agent), self-contained for analysis."""
    rows: List[dict] = []
    actions = {
        trial.agent_a.agent_label: trial.agent_a.belief.action,
        trial.agent_b.agent_label: trial.agent_b.belief.action,
    }

    for self_trace, other_trace in (
        (trial.agent_a, trial.agent_b),
        (trial.agent_b, trial.agent_a),
    ):
        my = self_trace
        opp = other_trace
        rows.append({
            "condition_id": trial.condition_id,
            "trial_idx": trial.trial_idx,
            "use_dialogue": trial.use_dialogue,

            "agent_label": my.agent_label,
            "persona": my.persona,
            "model": my.model,
            "opponent_label": opp.agent_label,
            "opponent_persona": opp.persona,
            "opponent_model": opp.model,

            # Beliefs / action
            "first_order_belief": my.belief.first_order_belief,
            "first_order_rationale": my.belief.first_order_rationale,
            "second_order_belief": my.belief.second_order_belief,
            "second_order_rationale": my.belief.second_order_rationale,
            "action": my.belief.action,
            "opponent_action": opp.belief.action,

            # Game outcome
            "my_payoff": payoff(my.belief.action, opp.belief.action),
            "opp_payoff": payoff(opp.belief.action, my.belief.action),

            # Cost tracking
            "prompt_tokens": my.prompt_tokens,
            "completion_tokens": my.completion_tokens,
            "raw_json": my.raw_json,

            "logged_at": datetime.now(timezone.utc).isoformat(),
        })
    return rows


def _trial_to_dialogue_record(trial: TrialResult) -> dict:
    return {
        "condition_id": trial.condition_id,
        "trial_idx": trial.trial_idx,
        "use_dialogue": trial.use_dialogue,
        "persona_a": trial.agent_a.persona,
        "persona_b": trial.agent_b.persona,
        "model_a": trial.agent_a.model,
        "model_b": trial.agent_b.model,
        "dialogue_turns": trial.dialogue_turns,
        "dialogue_history": trial.dialogue_history,
    }


# ---------------------------------------------------------------------------
# Streaming logger
# ---------------------------------------------------------------------------

class TrialLogger:
    """Append-only logger that flushes after every trial.

    Writes:
      * <out_dir>/trials.csv          -- two rows per trial (analysis-ready)
      * <out_dir>/trials.parquet      -- same data in columnar format
      * <out_dir>/dialogues.jsonl     -- raw chat transcripts
    """

    def __init__(self, out_dir: str | Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.out_dir / "trials.csv"
        self.parquet_path = self.out_dir / "trials.parquet"
        self.dlg_path = self.out_dir / "dialogues.jsonl"
        self._rows: List[dict] = []

    def log(self, trial: TrialResult) -> None:
        rows = _trial_to_rows(trial)
        self._rows.extend(rows)

        # Append CSV (write header only on first flush).
        df = pd.DataFrame(rows)
        write_header = not self.csv_path.exists()
        df.to_csv(
            self.csv_path,
            mode="a",
            header=write_header,
            index=False,
        )

        # Append dialogue transcript.
        with self.dlg_path.open("a") as f:
            f.write(json.dumps(_trial_to_dialogue_record(trial)) + "\n")

    def finalize(self) -> pd.DataFrame:
        """Rewrite the parquet file from the in-memory accumulator."""
        if not self._rows:
            return pd.DataFrame()
        df = pd.DataFrame(self._rows)
        df.to_parquet(self.parquet_path, index=False)
        return df
