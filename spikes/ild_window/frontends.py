"""Table front ends per ILD window (scaffolding, no learning code). ITD is always the
pilot's stored itd_us; only the ILD table changes with the window key."""
from common_w import ALL_TABLES, RESULTS, load_ild, load_pilot
from scaffold.env import TableFrontEnd

_CACHE = {}
_ITD = {}


def frontend(wkey):
    if wkey not in _CACHE:
        if not _ITD:
            for n in ALL_TABLES:
                _ITD[n] = load_pilot(n)[0]
        _CACHE.clear()          # one window per process at a time keeps memory down
        _CACHE[wkey] = TableFrontEnd({n: (_ITD[n], load_ild(n, wkey)) for n in ALL_TABLES})
    return _CACHE[wkey]


def window_settings():
    """Proposed (centre edge dB, sigma_ILD ratio dB/us) per window, from analyze_windows.py."""
    import json
    s = json.load(open(RESULTS / "windows_summary.json"))
    return {w: (d["edge_proposed_db"], d["ratio_proposed_db_per_us"]) for w, d in s["windows"].items()}
