# Throwaway algorithms

**Everything in this folder is throwaway, AI-written code. Delete it once the scaffolding is trusted. Do not copy from it into the project's own algorithms: the team writes the real learning algorithms by hand (D24).**

- `tabular_td.py`: tabular Q-learning and SARSA, epsilon-greedy, gamma = 1. Copied unchanged from `spikes/head_ild_pilot/throwaway_algorithms/` (itself from `spikes/learning_pilot/`). It plugs in through `../scaffold/agent_api.py` and gets its state from `../scaffold/states.py` (states B and BI).

Nothing in `../scaffold/` or `../frontends.py` imports from here. Only `../run_learning.py` and `../check.py` connect the two, through the agent interface.
