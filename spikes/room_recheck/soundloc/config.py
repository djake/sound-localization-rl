"""Config loading and validation (spec/components/interfaces.md section 2). Spike quality.

Unknown key -> error naming the key. Missing required key -> error naming the key.
Returns a frozen (read-only) nested mapping.
"""
import tomllib
from types import MappingProxyType

NUM = (int, float)
TABLE_SCHEMA = {
    "table_id": str,
    "room": {"size_m": list, "rt60_target_s": NUM, "head_position_m": list},
    "receiver": {"kind": str, "mic_spacing_m": NUM},
    "source": {"distance_m": NUM, "signal": str, "burst_ms": NUM, "mic_snr_db": (str, int, float)},
    "grid": {"n_directions": int},
    "estimator": {"window_ms": NUM, "max_lag_us": (str, int, float), "upsample": int},
    "build": {"fs_hz": int, "speed_of_sound_m_s": NUM, "readings_per_cell": int, "seed": int},
}
ENV_SCHEMA = {"sigma_us": NUM, "step_limit": int, "declare_scale": NUM, "step_cost": NUM, "train_start_rule": str}
RUN_SCHEMA = {"seed": int, "eval_seed": int, "tables": {"train": str, "eval": list}, "env": ENV_SCHEMA}


class ConfigError(ValueError):
    pass


def _freeze(x):
    if isinstance(x, dict):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, list):
        return tuple(_freeze(v) for v in x)
    return x


def thaw(x):
    """Frozen config -> plain dicts and lists (for JSON)."""
    if isinstance(x, (dict, MappingProxyType)):
        return {k: thaw(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return [thaw(v) for v in x]
    return x


def _validate(data, schema, path=""):
    for key in data:
        if key not in schema:
            raise ConfigError(f"unknown config key '{path}{key}'")
    for key, typ in schema.items():
        if key not in data:
            raise ConfigError(f"missing config key '{path}{key}'")
        if isinstance(typ, dict):
            if not isinstance(data[key], dict):
                raise ConfigError(f"config key '{path}{key}' must be a section")
            _validate(data[key], typ, f"{path}{key}.")
        elif not isinstance(data[key], typ) or isinstance(data[key], bool):
            raise ConfigError(f"config key '{path}{key}' has the wrong type: {data[key]!r}")


def validate_table_config(data):
    data = thaw(data)
    _validate(data, TABLE_SCHEMA)
    tid = data["table_id"]
    if not tid or not all(ch.isascii() and (ch.isalnum() or ch == "_") for ch in tid):
        raise ConfigError(f"table_id '{tid}' may contain letters, digits and _ only")
    if data["receiver"]["kind"] != "point_mics":
        raise ConfigError("receiver.kind: only 'point_mics' is built in this spike")
    if data["source"]["signal"] != "white_noise":
        raise ConfigError("source.signal: only 'white_noise' is supported")
    if isinstance(data["source"]["mic_snr_db"], str) and data["source"]["mic_snr_db"] != "none":
        raise ConfigError("source.mic_snr_db must be 'none' or a number")
    if isinstance(data["estimator"]["max_lag_us"], str) and data["estimator"]["max_lag_us"] != "b_over_c":
        raise ConfigError("estimator.max_lag_us must be 'b_over_c' or a number")
    n = data["grid"]["n_directions"]
    if n <= 0 or n % 2:
        raise ConfigError("grid.n_directions must be a positive even integer")
    if data["room"]["rt60_target_s"] < 0 or data["build"]["readings_per_cell"] < 1:
        raise ConfigError("room.rt60_target_s must be >= 0 and build.readings_per_cell >= 1")
    return _freeze(data)


def load_table_config(path):
    with open(path, "rb") as f:
        return validate_table_config(tomllib.load(f))


def load_run_config(path):
    with open(path, "rb") as f:
        data = tomllib.load(f)
    _validate(data, RUN_SCHEMA)
    return _freeze(data)
