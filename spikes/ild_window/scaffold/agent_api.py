"""The agent interface. This is the only thing the training loop and the
evaluation know about an agent. Hand-written rules and learning algorithms both
implement it.

How the harness drives an agent, for one episode:

    obs_us = env.reset(split, episode_idx)
    agent.begin_episode(obs_us, greedy)
    done = False
    while not done:
        action = agent.act()
        obs_us, reward, done = env.step(action)
        agent.observe(reward, obs_us, done)

Rules of the contract:

  begin_episode(obs_us, greedy)
      Called once at the start of every episode with the first reading
      (a tuple (itd_us, ild_db); positive = source to the left).
      greedy=False is a training episode: explore and learn.
      greedy=True is an evaluation episode: no exploration, NO learning, and the
      agent must not draw from its random generator, so that how often we
      evaluate cannot change what is learned.

  act() -> int
      Return the action for the current step: 0 turn left, 1 turn right,
      2 listen, 3 declare. Called exactly once per step, after begin_episode or
      after an observe that had done=False.

  observe(reward, obs_us, done)
      The result of the action just returned by act().
      If done is False, obs_us is the new reading.
      If done is True, obs_us is None and the episode is over. This happens
      either because the agent declared, or because it used its 50th action
      without declaring (a timeout). The agent can tell the two apart by its own
      last action. There is nothing after a terminal step to bootstrap from.

  The agent never receives the heading, the source direction or the step
  counter. It may count its own steps.

Optional, used by the harness if present:

  policy_table() -> dict of plain lists/numbers that can go in a JSON file
      (for example the Q-table), so a trained policy can be saved (R2).
"""


class Agent:
    """Base class. Subclass it and fill in the three methods."""

    def begin_episode(self, obs_us, greedy):
        raise NotImplementedError

    def act(self):
        raise NotImplementedError

    def observe(self, reward, obs_us, done):
        raise NotImplementedError

    def policy_table(self):
        return None
