# Throwaway algorithms

**Everything in this folder is throwaway, AI-written code. Delete it once the scaffolding in `../scaffold/` is trusted.**

The team writes the real learning algorithms by hand. This folder exists only so the scaffolding (environment, state builders, agent interface, training loop, evaluation) could be exercised end to end before those exist.

- `tabular_td.py`: tabular Q-learning and SARSA, epsilon-greedy, gamma = 1. It plugs in through `scaffold/agent_api.py` and gets its state from `scaffold/states.py`.

Nothing in `../scaffold/` imports from here. The run scripts in the parent folder (`run_experiment.py`, `check.py`) are the only places that connect the two, and only through the agent interface.

Do not copy from this folder into the project's own algorithms.
