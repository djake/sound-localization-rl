"""One function per figure (spec analysis.md §2). Each writes <name>.pdf, <name>.png and the data
behind it, <name>.csv, to out_dir.

F1 (the head table against the raw KEMAR data) is the E0 pipeline check, which is not in the
report, so it is not built here. No figure shows the hand-written rules yet: they are deferred,
so the oracle is the reference instead.
"""
from pathlib import Path

import numpy as np

from soundloc import grid
from soundloc.agents.sarsa import SarsaSpec
from soundloc.analysis import style
from soundloc.analysis.results import ExperimentResults, room_label, write_csv
from soundloc.environment import Action
from soundloc.grid import BEHIND_STEPS, N_DIRECTIONS
from soundloc.harness.metrics import NEAR_STEPS, STEP_DEG, load_evaluation
from soundloc.harness.train import run_dir
from soundloc.table import load_named_table

# The two headline numbers (D58), as (key in the harness's files, axis label).
HEADLINE_METRICS = (
    ("completion", "Completion (%)"),
    ("actions_relative_to_oracle", "Actions relative to the oracle"),
)
# Completion is stored as a share and shown as a percentage.
SCALE = {"completion": 100.0, "actions_relative_to_oracle": 1.0}
# F12 shows this many episodes.
N_EXAMPLE_EPISODES = 3
ACTION_MARKERS = {Action.TURN_LEFT: "^", Action.TURN_RIGHT: "v", Action.LISTEN: "o", Action.DECLARE: "*"}
ACTION_NAMES = {Action.TURN_LEFT: "turn left", Action.TURN_RIGHT: "turn right", Action.LISTEN: "listen", Action.DECLARE: "declare"}


def signed_deg(relative_idx: int) -> float:
    """A direction relative to the nose in degrees, positive to the left: -171 to 180."""
    return grid.signed_steps(source_idx=relative_idx, heading_idx=0) * STEP_DEG


def f2_ild_by_room(*, training_rooms: tuple[str, ...], test_rooms: tuple[str, ...], echo_free_id: str, out_dir: Path) -> None:
    """ILD against the source's direction relative to the nose, averaged over every heading and
    every stored reading, in each training room (left) and test room (right), each with the echo-free
    room. Rooms are listed by RT60."""
    def mean_ild_by_direction(table_id: str) -> list[float]:
        ild_db = load_named_table(table_id).ild_db
        return [
            float(np.mean([ild_db[heading, grid.wrap_idx(heading + relative), :] for heading in range(N_DIRECTIONS)]))
            for relative in range(N_DIRECTIONS)
        ]

    def rt60_s(table_id: str) -> float:
        return load_named_table(table_id).meta["rt60_measured_s"]

    order = sorted(range(N_DIRECTIONS), key=signed_deg)
    x = [signed_deg(relative) for relative in order]

    figure, (axes,) = style.new_figure(1, 2, height_per_row=2.9)
    curves = {echo_free_id: mean_ild_by_direction(echo_free_id)}
    blues = ["#86b6ef", "#2a78d6", "#1a56a0", "#0d2f5e"]
    for ax, title, room_ids in zip(axes, ("Training rooms", "Test rooms"), (training_rooms, test_rooms)):
        ax.plot(x, [curves[echo_free_id][relative] for relative in order], color=style.INK, linewidth=1.6, label="echo-free")
        for table_id, color in zip(sorted(room_ids, key=rt60_s), blues):
            curves[table_id] = mean_ild_by_direction(table_id)
            ax.plot(x, [curves[table_id][relative] for relative in order], color=color, linewidth=1.1,
                    label=f"{room_label(table_id)} ({rt60_s(table_id):.2f} s)")
        ax.axhline(0, color=style.MUTED_INK, linewidth=0.6)
        ax.set_xticks([-180, -90, 0, 90, 180])
        style.style_axes(ax, title=title, xlabel="Source direction (°)", ylabel="ILD, 50 ms window (dB)" if ax is axes[0] else "")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, fontsize=style.SMALL_TEXT_SIZE, frameon=False)
    style.save_figure(figure, out_dir, "F2_ild_by_room")

    write_csv(out_dir / "F2_ild_by_room.csv", ["relative_deg", *curves],
              [[x[i], *(curves[table_id][relative] for table_id in curves)] for i, relative in enumerate(order)])


def f3_learning_curves(results: list[ExperimentResults], out_dir: Path) -> None:
    """Validation completion and actions relative to the oracle against training episodes: the
    median and interquartile range across runs, one line per setting."""
    figure, (axes,) = style.new_figure(1, 2, height_per_row=2.6)
    rows = []
    for series, result in enumerate(results):
        curves = result.summary["learning_curves"]
        thousands = np.array(curves["training_episodes"]["value"]) / 1000
        for ax, (metric, _) in zip(axes, HEADLINE_METRICS):
            median, q25, q75 = (np.array(curves[metric][key]) * SCALE[metric] for key in ("median", "q25", "q75"))
            color = style.SERIES_COLORS[series]
            ax.plot(thousands, median, color=color, linestyle=style.SERIES_LINESTYLES[series % 4], linewidth=1.1,
                    label=str(result.experiment.agent))
            ax.fill_between(thousands, q25, q75, color=color, alpha=0.15, linewidth=0)
        for i, n_trained in enumerate(curves["training_episodes"]["value"]):
            rows.append([result.experiment.name, n_trained, *(
                curves[metric][key][i] for metric, _ in HEADLINE_METRICS for key in ("median", "q25", "q75")
            )])

    decay_episodes = {result.experiment.agent.settings.decay_episodes for result in results
                      if isinstance(result.experiment.agent, SarsaSpec)}
    for ax, (metric, label) in zip(axes, HEADLINE_METRICS):
        ax.axhline(SCALE[metric], color=style.REFERENCE_COLOR, linestyle="--", linewidth=0.8, label="oracle")
        for episodes in decay_episodes:
            ax.axvline(episodes / 1000, color=style.REFERENCE_COLOR, linestyle=":", linewidth=0.8)
        style.style_axes(ax, title="", xlabel="Training episodes (thousands)", ylabel=label)
    axes[0].set_ylim(bottom=max(0.0, axes[0].get_ylim()[0]))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=style.SMALL_TEXT_SIZE, frameon=False)
    style.save_figure(figure, out_dir, "F3_learning_curves")

    write_csv(out_dir / "F3_learning_curves.csv",
              ["experiment", "training_episodes",
               *(f"{metric}_{key}" for metric, _ in HEADLINE_METRICS for key in ("median", "q25", "q75"))], rows)


def f4_completion_by_direction(shown: ExperimentResults, out_dir: Path) -> None:
    """Test completion by starting direction for the setting shown alone: the median and range
    across runs, with the starts near straight ahead and directly behind shaded."""
    by_run = np.array([run["test_all_rooms"]["by_direction"]["completion"] for run in shown.run_summaries]) * 100
    order = sorted(range(N_DIRECTIONS), key=signed_deg)
    x = [signed_deg(relative) for relative in order]
    median, low, high = (np.array([f(by_run[:, relative]) for relative in order]) for f in (np.median, np.min, np.max))

    figure, ((ax,),) = style.new_figure(1, 1, height_per_row=2.6)
    near_deg = NEAR_STEPS * STEP_DEG + STEP_DEG / 2
    for i, (start, end) in enumerate(((-near_deg, near_deg), (180 - near_deg, 180 + STEP_DEG / 2), (-180, -180 + near_deg))):
        ax.axvspan(start, end, color=style.REGION_SHADE, linewidth=0,
                   label="within 18° of ahead or behind" if i == 0 else None)
    color = style.SERIES_COLORS[0]
    ax.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0, label=f"range of {shown.experiment.n_runs} runs")
    ax.plot(x, median, color=color, marker="o", markersize=2.5, linewidth=1.1, label="median")
    ax.set_xticks([-180, -135, -90, -45, 0, 45, 90, 135, 180])
    style.style_axes(ax, title=str(shown.experiment.agent),
                     xlabel="Starting direction of the source relative to the nose (°, positive to the left)",
                     ylabel="Completion (%)")
    handles, labels = ax.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=style.SMALL_TEXT_SIZE, frameon=False)
    style.save_figure(figure, out_dir, "F4_completion_by_direction")

    write_csv(out_dir / "F4_completion_by_direction.csv",
              ["relative_deg", "start_dir", "completion_median", "completion_min", "completion_max"],
              [[x[i], relative, float(median[i]) / 100, float(low[i]) / 100, float(high[i]) / 100]
               for i, relative in enumerate(order)])


def f9_rooms(results: list[ExperimentResults], out_dir: Path) -> None:
    """Test completion and actions relative to the oracle in each test room: the median and range
    across runs, read from the experiment summaries, for every experiment given. Rooms are in order of
    RT60."""
    rooms = sorted(
        results[0].experiment.sound_environment.test_rooms,
        key=lambda table_id: load_named_table(table_id).meta["rt60_measured_s"],
    )
    figure, (axes,) = style.new_figure(1, 2, height_per_row=2.6)
    offsets = np.linspace(-0.24, 0.24, len(results))
    rows = []
    for series, result in enumerate(results):
        for ax, (metric, _) in zip(axes, HEADLINE_METRICS):
            values = [result.summary["test"][room][metric] for room in rooms]
            median, low, high = (np.array([value[key] for value in values]) * SCALE[metric] for key in ("median", "min", "max"))
            x = np.arange(len(rooms)) + offsets[series]
            ax.errorbar(x, median, yerr=[median - low, high - median], fmt="o", markersize=3, linewidth=1,
                        color=style.SERIES_COLORS[series], label=str(result.experiment.agent))
        for room in rooms:
            for metric, _ in HEADLINE_METRICS:
                value = result.summary["test"][room][metric]
                rows.append([result.experiment.name, room, metric, value["median"], value["min"], value["max"]])

    for ax, (metric, label) in zip(axes, HEADLINE_METRICS):
        ax.axhline(SCALE[metric], color=style.REFERENCE_COLOR, linestyle="--", linewidth=0.8, label="oracle")
        ax.set_xticks(range(len(rooms)), [room_label(room) for room in rooms])
        style.style_axes(ax, title="", xlabel="Test room", ylabel=label)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=2, fontsize=style.SMALL_TEXT_SIZE, frameon=False)
    style.save_figure(figure, out_dir, "F9_rooms")

    write_csv(out_dir / "F9_rooms.csv", ["experiment", "room", "metric", "median", "min", "max"], rows)


def f11_learning_rate_and_exploration(results: list[ExperimentResults], out_dir: Path) -> None:
    """Median test completion and actions relative to the oracle, every test room together, over
    the grid of starting learning rate and starting ε, read from the experiment summaries."""
    settings = {
        (result.experiment.agent.settings.alpha_start, result.experiment.agent.settings.epsilon_start): result
        for result in results if isinstance(result.experiment.agent, SarsaSpec)
    }
    if len(settings) != len(results):
        raise ValueError("F11 needs one SARSA experiment per (starting learning rate, starting ε)")
    alphas = sorted({alpha for alpha, _ in settings})
    epsilons = sorted({epsilon for _, epsilon in settings})

    figure, (axes,) = style.new_figure(1, 2, height_per_row=2.2)
    rows = []
    for ax, (metric, label) in zip(axes, HEADLINE_METRICS):
        grid_values = np.full((len(epsilons), len(alphas)), np.nan)
        for (alpha, epsilon), result in settings.items():
            median = result.summary["test_all_rooms"][metric]["median"]
            grid_values[epsilons.index(epsilon), alphas.index(alpha)] = median
            rows.append([alpha, epsilon, metric, median])
        shown = grid_values * SCALE[metric]
        ax.imshow(shown, cmap="Blues" if metric == "completion" else "Blues_r", aspect="auto", origin="lower")
        for row, column in np.ndindex(shown.shape):
            text = f"{shown[row, column]:.1f}" if metric == "completion" else f"{shown[row, column]:.3f}"
            ax.text(column, row, text, ha="center", va="center", fontsize=style.TEXT_SIZE, color=style.INK,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.7, "pad": 1.5})
        ax.set_xticks(range(len(alphas)), [f"{alpha:g}" for alpha in alphas])
        ax.set_yticks(range(len(epsilons)), [f"{epsilon:g}" for epsilon in epsilons])
        style.style_axes(ax, title=label, xlabel="Starting learning rate α₀", ylabel="Starting ε₀")
        ax.grid(False)
    style.save_figure(figure, out_dir, "F11_learning_rate_and_exploration")

    write_csv(out_dir / "F11_learning_rate_and_exploration.csv", ["alpha_start", "epsilon_start", "metric", "median"], rows)


def f12_example_episodes(shown: ExperimentResults, *, runs_dir: Path, out_dir: Path) -> None:
    """Example test episodes that start with the source near directly behind (within 18°), for
    the setting shown alone. The episodes are picked by a fixed rule: run 0, the first test room,
    and the lowest episode numbers among those logged step by step."""
    room = shown.experiment.sound_environment.test_rooms[0]
    evaluation = load_evaluation(run_dir(shown.experiment, 0, runs_dir=runs_dir) / "eval" / f"test__{room}.npz")
    start_dir_by_episode = dict(zip(evaluation["episode_idx"].tolist(), evaluation["start_dir"].tolist()))
    near_behind = [
        row for row, episode_idx in enumerate(evaluation["traj_episode_idx"].tolist())
        if grid.error_steps(start_dir_by_episode[episode_idx], BEHIND_STEPS) <= NEAR_STEPS
    ][:N_EXAMPLE_EPISODES]

    figure, ((angle_ax,), (itd_ax,)) = style.new_figure(2, 1, height_per_row=1.9)
    rows = []
    for series, row in enumerate(near_behind):
        episode_idx = int(evaluation["traj_episode_idx"][row])
        headings = [int(heading) for heading in evaluation["heading_idx"][row] if heading >= 0]
        source_idx = grid.wrap_idx(headings[0] + start_dir_by_episode[episode_idx])
        angles = [grid.error_steps(heading, source_idx) * STEP_DEG for heading in headings]
        itd_us = evaluation["obs_itd_us"][row][:len(headings)]
        actions = evaluation["action"][row][:len(headings)].tolist()
        steps = range(len(headings))
        color = style.SERIES_COLORS[series]

        angle_ax.plot(steps, angles, color=color, linewidth=0.8, linestyle=style.SERIES_LINESTYLES[series],
                      label=f"episode {episode_idx}")
        for step, action in zip(steps, actions):
            if action >= 0:
                angle_ax.plot(step, angles[step], marker=ACTION_MARKERS[Action(action)], color=color, markersize=4,
                              linestyle="none")
        itd_ax.plot(steps, itd_us, color=color, marker=".", markersize=3, linewidth=0.8,
                    linestyle=style.SERIES_LINESTYLES[series])
        for step in steps:
            rows.append([episode_idx, start_dir_by_episode[episode_idx], step, headings[step], angles[step],
                         float(itd_us[step]), float(evaluation["obs_ild_db"][row][step]), actions[step]])

    for action, marker in ACTION_MARKERS.items():
        angle_ax.plot([], [], marker=marker, color=style.SECONDARY_INK, linestyle="none", markersize=4,
                      label=ACTION_NAMES[action])
    angle_ax.set_yticks([0, 45, 90, 135, 180])
    style.style_axes(angle_ax, title=f"Starting near directly behind, room {room_label(room)}",
                     xlabel="", ylabel="Nose to source (°)")
    style.legend_right_of(angle_ax)
    itd_ax.axhline(0, color=style.MUTED_INK, linewidth=0.6)
    style.style_axes(itd_ax, title="ITD the agent was given", xlabel="Step", ylabel="ITD (µs)")
    style.save_figure(figure, out_dir, "F12_example_episodes")

    write_csv(out_dir / "F12_example_episodes.csv",
              ["episode_idx", "start_dir", "step", "heading_idx", "nose_to_source_deg", "obs_itd_us", "obs_ild_db", "action"],
              rows)


# F16's front-back pair: a source 27° to the left in front, and its mirror 153° to the left behind.
FRONT_BACK_PAIR_STEPS = (3, 17)


def f16_itd_and_bins(room_ids: tuple[str, ...], *, center_edge_us: float, far_edge_us: float, sigma_us: float,
                     out_dir: Path) -> None:
    """The ITD the agent hears against the source's direction relative to the nose, averaged over
    every heading, stored reading and room, with ±1 σ of the internal noise, the agent's five ITD
    bins at the current heading, and one front-back pair that falls in the same bin. The rooms differ by under a
    microsecond, so they are drawn as one curve; each room's curve is in the CSV."""
    def mean_itd_by_direction(table_id: str) -> np.ndarray:
        itd_us = load_named_table(table_id).itd_us
        return np.array([
            float(np.mean([itd_us[heading, grid.wrap_idx(heading + relative), :] for heading in range(N_DIRECTIONS)]))
            for relative in range(N_DIRECTIONS)
        ])

    by_room = {table_id: mean_itd_by_direction(table_id) for table_id in room_ids}
    mean = np.mean(list(by_room.values()), axis=0)
    # Close the circle, so the curve runs from -180° to +180°.
    order = sorted(range(N_DIRECTIONS), key=signed_deg)
    x = np.array([signed_deg(relative) for relative in order])
    y = mean[order]
    x_line, y_line = np.concatenate([[-180.0], x]), np.concatenate([[y[-1]], y])

    figure, ((ax,),) = style.new_figure(1, 1, height_per_row=2.7)
    color = style.SERIES_COLORS[0]
    ax.fill_between(x_line, y_line - sigma_us, y_line + sigma_us, color=color, alpha=0.15, linewidth=0,
                    label=f"±1σ noise ({sigma_us:g} µs)")
    ax.plot(x_line, y_line, color=color, linewidth=1.1, label="mean ITD, training rooms")
    ax.plot(x, y, color=color, marker="o", markersize=2.5, linestyle="none", label="the 40 directions")
    for edge in (-far_edge_us, -center_edge_us, center_edge_us, far_edge_us):
        ax.axhline(edge, color=style.MUTED_INK, linestyle="--", linewidth=0.7)
    # Each bin's name, at its middle, outside the plot on the right.
    top = float(np.max(np.abs(y_line))) + sigma_us
    bins = (("far left", far_edge_us, top), ("left", center_edge_us, far_edge_us), ("center", -center_edge_us, center_edge_us),
            ("right", -far_edge_us, -center_edge_us), ("far right", -top, -far_edge_us))
    for name, low, high in bins:
        ax.annotate(name, xy=(1.01, (low + high) / 2), xycoords=("axes fraction", "data"), va="center",
                    fontsize=style.SMALL_TEXT_SIZE, color=style.SECONDARY_INK, annotation_clip=False)
    front, back = FRONT_BACK_PAIR_STEPS
    pair_x = [front * STEP_DEG, back * STEP_DEG]
    pair_y = [mean[front], mean[back]]
    ax.plot(pair_x, pair_y, color=style.INK, marker="o", markersize=3.5, linewidth=0.9)
    ax.annotate(f"same bin in front ({pair_x[0]:.0f}°)\nand behind ({pair_x[1]:.0f}°)",
                xy=(sum(pair_x) / 2, float(np.mean(pair_y))), xytext=(sum(pair_x) / 2, -0.58 * top), textcoords="data",
                ha="center", va="center", fontsize=style.SMALL_TEXT_SIZE, color=style.INK,
                arrowprops={"arrowstyle": "-", "color": style.INK, "linewidth": 0.6, "shrinkB": 2})
    ax.set_xticks([-180, -135, -90, -45, 0, 45, 90, 135, 180])
    ax.set_xlim(-180, 180)
    ax.set_ylim(-top, top)
    style.style_axes(ax, title="", xlabel="Source direction relative to the nose (°, positive to the left)",
                     ylabel="ITD (µs)")
    handles, labels = ax.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=style.SMALL_TEXT_SIZE, frameon=False)
    style.save_figure(figure, out_dir, "F16_itd_and_bins")

    write_csv(out_dir / "F16_itd_and_bins.csv", ["relative_deg", "itd_mean_us", *(f"itd_{table_id}_us" for table_id in by_room)],
              [[float(x[i]), float(mean[relative]), *(float(by_room[table_id][relative]) for table_id in by_room)]
               for i, relative in enumerate(order)])
