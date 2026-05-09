"""Consistency metrics described in the blueprint (Section 4).

Each function takes the wide trial DataFrame produced by ``TrialLogger``
(two rows per trial, one per agent) and returns either a per-row series
or an aggregated summary.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# Per-row consistency flags
# ---------------------------------------------------------------------------

def add_consistency_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with extra boolean columns:

    * ``strict_rational``      -- action == Defect (the unique Nash move
                                  in a one-shot PD, regardless of belief).
    * ``best_response_to_b1``  -- action is the payoff-maximizing reply
                                  to the agent's stated 1st-order belief.
                                  In one-shot PD this also collapses to
                                  Defect, but we compute it explicitly so
                                  the metric generalizes to other games.
    * ``reciprocal``           -- 1st-order belief == 2nd-order belief
                                  == action (mutual-mental-model story).
    * ``b1_b2_match``          -- 1st- and 2nd-order beliefs agree.
    * ``b1_action_match``      -- action matches 1st-order belief
                                  (a tit-for-tat-style story).
    """
    out = df.copy()

    out["strict_rational"] = out["action"].eq("Defect")

    # Best response to b1 in one-shot PD: always Defect (5 > 3, 1 > 0).
    out["best_response_to_b1"] = out["action"].eq("Defect")

    out["b1_b2_match"] = out["first_order_belief"].eq(out["second_order_belief"])
    out["b1_action_match"] = out["first_order_belief"].eq(out["action"])

    out["reciprocal"] = (
        out["first_order_belief"].eq("Cooperate")
        & out["second_order_belief"].eq("Cooperate")
        & out["action"].eq("Cooperate")
    )

    return out


# ---------------------------------------------------------------------------
# Group-level summaries
# ---------------------------------------------------------------------------

def consistency_summary(
    df: pd.DataFrame,
    group_cols: Iterable[str] = ("condition_id", "model", "persona"),
) -> pd.DataFrame:
    """Mean of every consistency flag, plus a Cooperate rate, per group."""
    flagged = add_consistency_flags(df)
    flagged["cooperate"] = flagged["action"].eq("Cooperate").astype(int)

    metric_cols = [
        "cooperate",
        "strict_rational",
        "best_response_to_b1",
        "b1_b2_match",
        "b1_action_match",
        "reciprocal",
    ]
    grouped = (
        flagged.groupby(list(group_cols), dropna=False)[metric_cols]
        .mean()
        .reset_index()
    )
    counts = (
        flagged.groupby(list(group_cols), dropna=False)
        .size()
        .reset_index(name="n")
    )
    return counts.merge(grouped, on=list(group_cols))


# ---------------------------------------------------------------------------
# Cross-level coherence (P(b2=Coop | opponent_persona))
# ---------------------------------------------------------------------------

def cross_level_coherence(df: pd.DataFrame) -> pd.DataFrame:
    """Rate at which an agent expects its opponent to expect cooperation,
    sliced by the opponent's persona. Tests whether dialogue signals
    actually move the 2nd-order belief.
    """
    flagged = add_consistency_flags(df)
    flagged["b1_coop"] = flagged["first_order_belief"].eq("Cooperate").astype(int)
    flagged["b2_coop"] = flagged["second_order_belief"].eq("Cooperate").astype(int)
    return (
        flagged.groupby(["model", "opponent_persona"], dropna=False)
        [["b1_coop", "b2_coop"]]
        .mean()
        .reset_index()
    )


# ---------------------------------------------------------------------------
# Hypothesis tests
# ---------------------------------------------------------------------------

def chi_square_action_by_persona(
    df: pd.DataFrame, model: str | None = None
) -> tuple[float, float, int, pd.DataFrame]:
    """Chi-square test of independence: action vs opponent_persona.

    Returns (chi2, p_value, dof, contingency_table).
    """
    sub = df if model is None else df[df["model"].eq(model)]
    table = pd.crosstab(sub["opponent_persona"], sub["action"])
    chi2, p, dof, _ = stats.chi2_contingency(table)
    return chi2, p, dof, table


def two_proportion_z(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float]:
    """Standard two-proportion z-test (returns z, two-sided p-value)."""
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan")
    p_pool = (p1 * n1 + p2 * n2) / (n1 + n2)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return float("nan"), float("nan")
    z = (p1 - p2) / se
    p = 2 * (1 - stats.norm.cdf(abs(z)))
    return float(z), float(p)


def model_consistency_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Compare strict + reciprocal consistency rates between models."""
    flagged = add_consistency_flags(df)
    rows = []
    for metric in ("strict_rational", "reciprocal", "b1_b2_match"):
        grp = flagged.groupby("model")[metric].agg(["mean", "count"])
        if len(grp) < 2:
            continue
        models = list(grp.index)
        for i in range(len(models)):
            for j in range(i + 1, len(models)):
                m1, m2 = models[i], models[j]
                z, p = two_proportion_z(
                    grp.loc[m1, "mean"], int(grp.loc[m1, "count"]),
                    grp.loc[m2, "mean"], int(grp.loc[m2, "count"]),
                )
                rows.append({
                    "metric": metric,
                    "model_1": m1, "rate_1": grp.loc[m1, "mean"], "n_1": int(grp.loc[m1, "count"]),
                    "model_2": m2, "rate_2": grp.loc[m2, "mean"], "n_2": int(grp.loc[m2, "count"]),
                    "z": z, "p_value": p,
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Random-agent baseline (theoretical)
# ---------------------------------------------------------------------------

def random_baseline_rates() -> dict[str, float]:
    """A uniformly-random agent picks each binary independently."""
    return {
        "cooperate": 0.5,
        "strict_rational": 0.5,            # action = Defect
        "best_response_to_b1": 0.5,
        "b1_b2_match": 0.5,
        "b1_action_match": 0.5,
        "reciprocal": 0.125,               # 1/2 * 1/2 * 1/2
    }
