# DQN learning test: brief for whoever runs it

**Goal.** Find out how many training episodes a DQN needs to level off on our task, and roughly how close it gets to SARSA. The answer sets E2's cost. Speed is already measured ([RESULTS.md](RESULTS.md)).

**Setup.** `uv sync`, then `uv run python spikes/dqn_compute/check.py`. All four checks must pass.

## Step 1. Speed test on this machine

- Run `speed_test.py`, with its parallel part using as many processes as the machine has cores.
- Save the results under `results/<machine name>/`, keeping the existing laptop results.
- Update `project_cost.py` to use the slowdown measured here instead of the assumed 2×.

## Step 2. Learning test (new script `learning_test.py`)

- **Versions** (otherwise the settings in `speed_test.dqn_settings`):
  - 2×64 units, update every 4 steps
  - 2×64 units, update every step
  - 2×128 units, update every 4 steps
  - 2×128 units, update every step
- **Runs:** 3 per version, seeds 0–2. If the machine has 16 or more cores, use 4 runs.
- **Training:** 400,000 episodes per run, using E1's environment (`SOUND_ENVIRONMENT` in `soundloc/experiments/e1.py`).
- **Validation:** a pass every 10,000 episodes on E1's 1,120 validation episodes. Record:
  - completion: declared with error 0;
  - actions relative to the oracle: mean actions ÷ mean oracle actions, with a timeout counted as its 50 actions;
  - mean return.
- **Saving:** write each run's curve to `results/learning/<version>/run_NN.json` as it goes, so a crash keeps partial results. Also record wall time and step counts.
- **Workers:** one process per run, all at once, with BLAS held to one thread.

## Step 3. Analysis

- **Learning-curve figure:** the DQN versions' median and range across runs, next to E1's featured SARSA setting. The SARSA validation curves are in `runs/E1_alpha0.01_epsilon0.1/run_*/summary.json`, recorded every 5,000 episodes.
- **Table, one row per version:**
  - best completion;
  - actions relative to the oracle at that point;
  - the episode at which it reaches 95% of its final level;
  - wall time per run.
- **RESULTS.md:** add a part 2 section that opens with a plain-language "so what."

## Rules

- Write only inside `spikes/dqn_compute/`.
- Don't change `soundloc/`, `spec/`, `report/` or `runs/`.
- Install nothing beyond `uv sync`.
- Commit only to this branch. Never push to `main`, open a PR or merge.
- If DQN doesn't learn, stop and report. Don't start tuning.
