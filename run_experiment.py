"""Entry point: run the full Prisoner's-Dilemma belief/action experiment.

Usage:
    python run_experiment.py                       # full sweep, defaults
    python run_experiment.py --trials 20           # 20 trials per condition
    python run_experiment.py --conditions main_gpt4omini_pp baseline_zs_gpt35turbo
    python run_experiment.py --concurrency 4 --out-dir data/run01
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import List

from tqdm.asyncio import tqdm_asyncio

from src import config as cfg
from src.api_client import StructuredParseError
from src.logger import TrialLogger
from src.pipeline import run_trial


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("run_experiment")


def _select_conditions(names: List[str] | None) -> List[cfg.Condition]:
    if not names:
        return cfg.CONDITIONS
    by_id = {c.condition_id: c for c in cfg.CONDITIONS}
    bad = [n for n in names if n not in by_id]
    if bad:
        raise SystemExit(
            f"Unknown condition id(s): {bad}\n"
            f"Available: {sorted(by_id)}"
        )
    return [by_id[n] for n in names]


async def _run_one(
    condition: cfg.Condition,
    trial_idx: int,
    semaphore: asyncio.Semaphore,
    logger: TrialLogger,
) -> bool:
    async with semaphore:
        try:
            result = await run_trial(condition, trial_idx)
        except StructuredParseError as e:
            log.error("[%s #%d] giving up: %s", condition.condition_id, trial_idx, e)
            return False
        except Exception as e:           # noqa: BLE001 -- runner should keep going
            log.exception(
                "[%s #%d] unexpected error: %s",
                condition.condition_id, trial_idx, e,
            )
            return False
        logger.log(result)
        return True


async def run_all(
    conditions: List[cfg.Condition],
    out_dir: Path,
    concurrency: int,
) -> None:
    logger = TrialLogger(out_dir)
    semaphore = asyncio.Semaphore(concurrency)

    tasks = []
    for condition in conditions:
        for trial_idx in range(condition.n_trials):
            tasks.append(_run_one(condition, trial_idx, semaphore, logger))

    log.info(
        "Launching %d trials across %d conditions (concurrency=%d) -> %s",
        len(tasks), len(conditions), concurrency, out_dir,
    )

    t0 = time.time()
    results = await tqdm_asyncio.gather(*tasks, desc="trials")
    df = logger.finalize()
    elapsed = time.time() - t0

    n_ok = sum(results)
    n_fail = len(results) - n_ok
    log.info(
        "Done in %.1fs -- %d OK / %d failed -- %d rows logged.",
        elapsed, n_ok, n_fail, len(df),
    )
    log.info("Outputs: %s", out_dir.resolve())


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--trials", type=int, default=None,
        help="Override n_trials for every condition (default: per-condition).",
    )
    p.add_argument(
        "--conditions", nargs="+", default=None,
        help="Subset of condition ids to run (default: all).",
    )
    p.add_argument(
        "--out-dir", type=Path, default=Path("data"),
        help="Where to write trials.csv / trials.parquet / dialogues.jsonl.",
    )
    p.add_argument(
        "--concurrency", type=int, default=cfg.MAX_CONCURRENCY,
        help="Max concurrent trials (default from src.config).",
    )
    p.add_argument(
        "--list", action="store_true",
        help="List available conditions and exit.",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if args.list:
        for c in cfg.CONDITIONS:
            print(
                f"{c.condition_id:35s}  "
                f"A={c.persona_a:7s} B={c.persona_b:7s}  "
                f"models=({c.model_a}, {c.model_b})  "
                f"dialogue={c.use_dialogue}  "
                f"n={c.n_trials}"
            )
        return

    conditions = _select_conditions(args.conditions)
    if args.trials is not None:
        conditions = [replace(c, n_trials=args.trials) for c in conditions]

    asyncio.run(run_all(conditions, args.out_dir, args.concurrency))


if __name__ == "__main__":
    sys.exit(main())
