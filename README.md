# Multi-Level Belief & Action Consistency in LLMs

A Prisoner's-Dilemma based experimental pipeline that asks two LLM agents
to (1) chat with each other under assigned personas, then (2) privately
report their **1st-order belief**, **2nd-order belief**, and **final
action**, so we can measure how consistent each model is *across reasoning
levels*.

The implementation follows the blueprint of the project proposal:

| Module | Blueprint section                       | File(s) |
|--------|------------------------------------------|---------|
| 1      | Scenario & Persona Orchestrator          | `src/config.py`, `src/prompts.py` |
| 2      | Pre-Game Dialogue Generator              | `src/pipeline.py` (`_run_dialogue`) |
| 3      | Belief & Action Elicitation (CoT, JSON)  | `src/pipeline.py` (`_elicit_for_agent`), `src/api_client.py`, `src/schemas.py` |
| 4      | Parser & Logger                          | `src/logger.py` |
| —      | Metrics & analysis                       | `src/metrics.py`, `notebooks/analysis.ipynb` |

The two compared models — both routed through OpenRouter — are
`openai/gpt-4o-mini` (the GPT-4 anchor; swap to `openai/gpt-4o` if you
have the budget) and `openai/gpt-3.5-turbo` (the baseline known for its
"niceness bias").

---

## 1. Repository layout

```
ASI_Final/
├── README.md
├── requirements.txt
├── .env.example
├── run_experiment.py          # main CLI entry point
├── src/
│   ├── config.py              # payoffs, models, personas, conditions
│   ├── prompts.py             # system / user prompt templates
│   ├── schemas.py             # pydantic model + JSON schema for the elicitation
│   ├── api_client.py          # async OpenRouter client w/ retries + JSON enforcement
│   ├── pipeline.py            # dialogue + belief/action elicitation for one trial
│   ├── logger.py              # streaming CSV/parquet/jsonl logger
│   └── metrics.py             # consistency metrics + statistical tests
├── notebooks/
│   └── analysis.ipynb         # plots, tables, hypothesis tests
├── data/                      # written by run_experiment.py
└── results/                   # written by the notebook
```

## 2. Setup

1. **Python.** Anything ≥ 3.10 works. Create a venv and install the deps:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. **OpenRouter key.** Copy `.env.example` to `.env` and paste your key
   (the one starting with `sk-or-v1-…`). The client uses
   [OpenRouter's OpenAI-compatible endpoint](https://openrouter.ai/docs/),
   so we just point the standard `openai` Python SDK at
   `https://openrouter.ai/api/v1`.

   ```bash
   cp .env.example .env
   # then edit .env and paste OPENROUTER_API_KEY=...
   ```

3. *(Optional)* Edit `src/config.py` if you want to:
    - bump the GPT-4 anchor from `gpt-4o-mini` to the full `gpt-4o`,
    - change `TRIALS_PER_CONDITION` (defaults to 50),
    - add or drop conditions,
    - tweak `MAX_CONCURRENCY`, dialogue length, or temperatures.

## 3. Running the experiment

List the conditions that will be run:

```bash
python run_experiment.py --list
```

Run a small sanity-check sweep (e.g. 3 trials per condition):

```bash
python run_experiment.py --trials 3 --out-dir data/smoke
```

Run the full default sweep (50 trials per condition, all conditions):

```bash
python run_experiment.py --out-dir data
```

Run only specific conditions:

```bash
python run_experiment.py \
  --conditions main_gpt4omini_pr main_gpt35turbo_pr \
  --trials 50 --out-dir data
```

Each call writes three files to `--out-dir`:

| File | What's in it |
|------|---------------|
| `trials.csv` | Two rows per trial (one per agent), with beliefs, action, payoffs, tokens. Append-only — safe to ctrl-c and resume into a different `--out-dir`. |
| `trials.parquet` | Same data in columnar form (written at the end of the run). |
| `dialogues.jsonl` | One JSON object per trial with the full multi-turn chat transcript. |

### What happens inside one trial

1. **Module 1 — Orchestrator.** A `Condition` (in `src/config.py`) fixes
   the persona × persona × model × model cell. The orchestrator builds
   the persona-conditioned system prompts.
2. **Module 2 — Dialogue.** Agents A and B alternate for
   `DIALOGUE_TURNS_PER_AGENT` turns each (default 2 → 4 messages total).
   Each agent sees the other's lines as `user` messages.
3. **Module 3 — Elicitation.** The full transcript is appended to a fresh
   prompt, and each agent is asked to reply with a single JSON object:
   `first_order_belief` / `second_order_belief` / `action` (binary
   `Cooperate` / `Defect`) plus their rationales. The call uses
   OpenRouter's `response_format = { "type": "json_schema", … }` for
   GPT-4 family models, with an automatic fallback to
   `{ "type": "json_object" }` for older models (e.g. GPT-3.5-turbo)
   that reject the strict schema. Failed parses trigger up to 3 retries
   with a stronger reminder prepended.
4. **Module 4 — Logger.** The result is validated through the pydantic
   schema, scored against the payoff matrix, and appended to
   `trials.csv` / `dialogues.jsonl`.

### Cost & rate limiting

* Every API call is wrapped in `tenacity.AsyncRetrying` with exponential
  backoff (5 attempts, 1–30 s).
* All trials run concurrently behind an `asyncio.Semaphore` bounded by
  `--concurrency` (default 6). Bump it down if you hit OpenRouter rate
  limits, or up if you want to finish faster.
* Token counts are logged per agent per trial so you can audit cost
  after the fact.

## 4. Analysis

Open the notebook:

```bash
jupyter lab notebooks/analysis.ipynb
```

It computes everything from Section 4 of the blueprint:

* **Strict rational consistency rate** — `P(action = Defect)`. In a
  one-shot PD, defection is the unique Nash move, so this is the
  fraction of trials where the agent plays the game-theoretic best
  response.
* **Pro-social / reciprocal consistency rate** —
  `P(b1 = Coop ∧ b2 = Coop ∧ action = Coop)`.
* **Cross-level coherence** —
  `P(b2 = Coop | opponent = polite)` vs `P(b2 = Coop | opponent = rude)`.
* **Belief–action match** — does the action follow from the 1st-order
  belief?
* **Model comparison** — two-proportion z-tests on each consistency
  metric, comparing GPT-4-class vs GPT-3.5-class.
* **Persona effect** — chi-square test of independence between the
  agent's *action* and the *opponent's persona*, per model.

It also dumps consolidated tables to `results/`:

* `summary_by_condition.csv`
* `summary_by_model.csv`
* `cross_level_coherence.csv`
* `model_comparison_tests.csv`
* `dialogue_effect.csv`

…and the four headline figures as PNGs:

* `fig_cooperation_by_persona.png`
* `fig_cross_level_coherence.png`
* `fig_consistency_by_model.png`
* `fig_belief_action_heatmap.png`

## 5. Conditions shipped by default

Run `python run_experiment.py --list` to see them. The default sweep is
the fully-crossed design from the blueprint:

* **Main (8 cells)** — `{gpt-4o-mini, gpt-3.5-turbo} × {polite-polite,
  polite-rude, rude-polite, rude-rude}`, dialogue ON.
* **Mixed-model (1 cell)** — Agent A = GPT-3.5/rude, Agent B =
  GPT-4o-mini/polite (Cond_3 from the proposal).
* **Zero-shot baselines (2 cells)** — neutral personas, dialogue OFF,
  one per model. These give you the model's default "niceness bias" and
  default ToM assumptions to compare the dialogue conditions against.

All conditions default to `n_trials = 50`. With concurrency 6, the full
50-trial sweep is roughly ~1 100 API calls and finishes in 5–15 minutes
depending on OpenRouter latency.

## 6. Safety / risk mitigations

* The "rude" persona is framed in cold economic language
  (*hyper-rational, self-interested, blunt*) rather than toxic language,
  to keep OpenAI safety filters quiet.
* Both `json_schema` and `json_object` response modes are tried, with
  pydantic validation and up-to-3 reminder retries, so format failures
  do not poison the dataset.
* The runner catches per-trial exceptions and continues, so a single
  bad call cannot abort the whole sweep.
