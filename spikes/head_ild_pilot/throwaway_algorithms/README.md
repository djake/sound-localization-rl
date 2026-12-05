# Throwaway algorithms

**Everything in this folder is throwaway, AI-written code. Delete it once the scaffolding in `../scaffold/` is trusted. Do not copy from it into the project's own algorithms: the team writes the real learning algorithms by hand (D24).**

- `tabular_td.py`: tabular Q-learning and SARSA, epsilon-greedy, gamma = 1. Copied unchanged (apart from the first docstring line) from `spikes/learning_pilot/throwaway_algorithms/`. It plugs in through `../scaffold/agent_api.py` and gets its state from `../scaffold/states.py` (states B and BI).

Nothing in `../scaffold/` imports from here. Only `../run_learning.py` and `../check.py` connect the two, through the agent interface.
