# Throwaway algorithms

**Everything in this folder is throwaway, AI-written code. Delete it once the scaffolding is trusted. Do not copy from it into the project's own algorithms: the team writes the real learning algorithms by hand (D24).**

- `tabular_td.py`: tabular Q-learning and SARSA, epsilon-greedy, gamma = 1. Copied unchanged from `spikes/ild_window/throwaway_algorithms/` (itself from the head + ILD pilot and the learning pilot). It plugs in through `../scaffold/agent_api.py` and gets its state from `../scaffold/states.py` (state BI).

Nothing in `../scaffold/` imports from here. Only `../run_learning.py` and `../check.py` connect the two, through the agent interface.
