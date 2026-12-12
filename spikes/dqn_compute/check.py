"""Checks that the throwaway DQN is a working DQN, so its timings mean something.

    uv run python spikes/dqn_compute/check.py

1. Backprop matches finite differences.
2. Updates on a fixed set of transitions drive the TD loss down.
3. Greedy episodes change nothing: parameters, buffer, step count, random generator (spec R5).
4. The real harness (run_episode) drives it through training and validation episodes.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from dqn import N_FEATURES, DqnAgent, DqnSettings, DqnSpec, Mlp  # noqa: E402

from soundloc.environment import Split  # noqa: E402
from soundloc.experiments.e1 import SOUND_ENVIRONMENT  # noqa: E402
from soundloc.harness.episode import run_episode  # noqa: E402

SETTINGS = DqnSettings(
    hidden=64, learning_rate=1e-3, batch_size=64, buffer_size=50_000, learn_start=500, update_every=1,
    target_sync_steps=1_000, epsilon_start=1.0, epsilon_end=0.05, decay_episodes=1_000,
)


def check_gradients() -> None:
    rng = np.random.default_rng(0)
    net = Mlp([N_FEATURES, 8, 8, 4], rng)
    x = rng.normal(size=(5, N_FEATURES))
    w_out = rng.normal(size=(5, 4))

    def loss() -> float:
        return float(np.sum(net.forward(x) * w_out))

    _, grads = net.forward_backward(x, lambda out: w_out)
    worst = 0.0
    for p, g in zip(net.params, grads):
        for idx in np.ndindex(p.shape):
            old = p[idx]
            p[idx] = old + 1e-6
            up = loss()
            p[idx] = old - 1e-6
            down = loss()
            p[idx] = old
            numeric = (up - down) / 2e-6
            worst = max(worst, abs(numeric - g[idx]) / max(1.0, abs(numeric)))
    assert worst < 1e-5, worst
    print(f"1. gradients match finite differences (worst relative error {worst:.1e})")


def check_loss_falls() -> None:
    agent = DqnAgent(SETTINGS, np.random.default_rng(1))
    rng = np.random.default_rng(2)
    for _ in range(2_000):
        done = rng.random() < 0.3
        agent.buffer.add(rng.normal(size=N_FEATURES), int(rng.integers(4)), float(rng.normal()), None if done else rng.normal(size=N_FEATURES), done)
    # Freeze the targets: with the target network fixed this is plain regression.
    first = np.mean([agent._learn() for _ in range(20)])
    for _ in range(2_000):
        agent._learn()
    last = np.mean([agent._learn() for _ in range(20)])
    assert last < 0.7 * first, (first, last)
    print(f"2. TD loss falls on fixed transitions ({first:.3f} → {last:.3f})")


def check_greedy_changes_nothing_and_harness_runs() -> None:
    environment = SOUND_ENVIRONMENT.build(0)
    agent = DqnSpec(SETTINGS).build(seed=0)
    n_steps = 0
    for episode_idx in range(300):
        log = run_episode(agent, environment, Split.TRAIN, episode_idx, greedy=False, room=None, record_trajectory=False)
        n_steps += log.n_actions
    assert agent.n_training_steps == n_steps and agent.n_updates > 0

    params = [p.copy() for p in agent.online.params]
    rng_state = agent.rng.bit_generator.state
    before = (agent.n_training_steps, agent.buffer.size, agent.n_updates, agent.n_training_episodes_begun)
    for episode_idx in range(200):
        run_episode(agent, environment, Split.VALIDATION, episode_idx, greedy=True, room=None, record_trajectory=False)
    assert all(np.array_equal(a, b) for a, b in zip(params, agent.online.params))
    assert agent.rng.bit_generator.state == rng_state
    assert (agent.n_training_steps, agent.buffer.size, agent.n_updates, agent.n_training_episodes_begun) == before
    print(f"3. greedy episodes change nothing (200 validation episodes)")
    print(f"4. harness drives it: 300 training episodes, {n_steps} steps, {agent.n_updates} updates")


if __name__ == "__main__":
    check_gradients()
    check_loss_falls()
    check_greedy_changes_nothing_and_harness_runs()
    print("All checks pass.")
