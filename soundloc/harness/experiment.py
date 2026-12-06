"""An experiment, described in one place: the agent's hyperparameters, the environment config,
and the testbed config.

    Experiment(
        name=...,
        agent=SarsaSpec(TabularAgentSettings(...)),       # agent hyperparameters
        sound_environment=SoundEnvironmentSpec(...),      # environment config
        testbed=Testbed(...),                             # testbed config
        n_runs=...,
    )

None of these has defaults: an experiment writes out every value, so it can be read as a
complete list (see soundloc/experiments/e1.py). Each run also writes the whole description to its
folder as config.json, so a run is fully described by its config (spec R1). This replaces the
spec's TOML run configs (D61).
"""
from dataclasses import asdict, dataclass

from soundloc.agents.agent import AgentSpec
from soundloc.sound_environment import SoundEnvironmentSpec



@dataclass(frozen=True)
class Testbed:
    """How every run is trained and scored. The same for every agent (spec §4.8, §4.10)."""
    training_episodes: int
    # Validate before training, then after every this many training episodes.
    validate_every: int
    # A multiple of 40 × the number of training rooms gives every starting direction and every
    # room the same number of episodes (the spec's 1,120 is 28 blocks of 40, 7 per room).
    validation_episodes: int
    # Every room is scored on the same test episodes, so differences between rooms are paired.
    test_episodes_per_room: int
    # The first this many test episodes in each room are logged step by step; the rest only as
    # summaries, to keep the files small (D49).
    test_episodes_logged_step_by_step: int
    run_test: bool

    def __post_init__(self) -> None:
        for name in ("training_episodes", "validate_every", "validation_episodes", "test_episodes_per_room"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        if not 0 <= self.test_episodes_logged_step_by_step <= self.test_episodes_per_room:
            raise ValueError("test_episodes_logged_step_by_step must be between 0 and test_episodes_per_room")


@dataclass(frozen=True)
class Experiment:
    """One agent setting, trained and scored n_runs times. The runs are independent repeats of
    the same setting."""
    # Names the experiment's folder, so letters, digits, ".", "_" and "-" only.
    name: str
    agent: AgentSpec
    sound_environment: SoundEnvironmentSpec
    testbed: Testbed
    n_runs: int

    def __post_init__(self) -> None:
        if not self.name or not all(c.isalnum() or c in "._-" for c in self.name):
            raise ValueError(f"name must use letters, digits, '.', '_' and '-' only, got {self.name!r}")
        if self.n_runs < 1:
            raise ValueError(f"n_runs must be at least 1, got {self.n_runs}")

    def run_config(self, *, run_idx: int, seed: int) -> dict:
        """Everything that defines one run, as plain data for config.json."""
        return {
            "experiment": self.name,
            "run_idx": run_idx,
            "seed": seed,
            "agent": {"kind": type(self.agent).__name__, **asdict(self.agent)},
            "sound_environment": asdict(self.sound_environment),
            "testbed": asdict(self.testbed),
        }
