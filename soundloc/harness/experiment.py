"""An experiment, described in one place: the agent's hyperparameters, the environment config,
and the testbed config.

    Experiment(
        name="E1_alpha0.1_epsilon0.3",
        agent=SarsaSpec(TabularAgentSettings(alpha_start=0.1, epsilon_start=0.3)),  # agent hyperparameters
        sound_environment=SoundEnvironmentSpec(),                                    # environment config
        testbed=Testbed(),                                                           # testbed config
    )

Every default is the spec's, so an experiment only names what it changes. Each run writes the
whole description, defaults included, to its folder as config.json, so a run is fully described
by its config (spec R1). This replaces the spec's TOML run configs (D61).
"""
from dataclasses import asdict, dataclass

from soundloc.agents.agent import AgentSpec
from soundloc.sound_environment import SoundEnvironmentSpec

N_SEEDS = 30


@dataclass(frozen=True)
class Testbed:
    """How every run is trained and scored. The same for every agent (spec §4.8, §4.10)."""
    training_episodes: int = 400_000
    # Validate before training, then after every this many training episodes.
    validate_every: int = 5_000
    # 1,120 = 28 blocks of 40, so every starting direction appears equally often, and each of
    # the 4 training rooms gets 7 blocks.
    validation_episodes: int = 1_120
    # Every room is scored on the same test episodes, so differences between rooms are paired.
    test_episodes_per_room: int = 20_000
    # The first this many test episodes in each room are logged step by step; the rest only as
    # summaries, to keep the files small (D49).
    trajectory_episodes: int = 1_000
    run_test: bool = True

    def __post_init__(self) -> None:
        for name in ("training_episodes", "validate_every", "validation_episodes", "test_episodes_per_room"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")
        if not 0 <= self.trajectory_episodes <= self.test_episodes_per_room:
            raise ValueError("trajectory_episodes must be between 0 and test_episodes_per_room")


@dataclass(frozen=True)
class Experiment:
    """One agent setting, trained and scored once for each seed."""
    # Names the experiment's folder, so letters, digits, ".", "_" and "-" only.
    name: str
    agent: AgentSpec
    sound_environment: SoundEnvironmentSpec = SoundEnvironmentSpec()
    testbed: Testbed = Testbed()
    seeds: tuple[int, ...] = tuple(range(N_SEEDS))

    def __post_init__(self) -> None:
        if not self.name or not all(c.isalnum() or c in "._-" for c in self.name):
            raise ValueError(f"name must use letters, digits, '.', '_' and '-' only, got {self.name!r}")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds must be non-empty with no repeats, got {self.seeds}")

    def run_config(self, seed: int) -> dict:
        """Everything that defines one run, as plain data for config.json."""
        return {
            "experiment": self.name,
            "seed": seed,
            "agent": {"kind": type(self.agent).__name__, **asdict(self.agent)},
            "sound_environment": asdict(self.sound_environment),
            "testbed": asdict(self.testbed),
        }
