"""Chip presets. Every entry is {"value", "unit", "source"}; load_preset returns SI values."""
import json
from pathlib import Path

from scipy.constants import e

UNITS = {"m": 1.0, "mm": 1e-3, "um": 1e-6, "nm": 1e-9, "m/s": 1.0,
         "s": 1.0, "us": 1e-6, "ns": 1e-9, "1/s": 1.0, "1/us": 1e6, "1/ns": 1e9,
         "Hz": 1.0, "GHz": 1e9, "eV": e, "keV": 1e3 * e, "meV": 1e-3 * e, "ueV": 1e-6 * e,
         "um^-3": 1e18, "1": 1.0}
META = ("name", "description", "extends")
_HERE = Path(__file__).parent


def _scale(v, f):
    if isinstance(v, list):
        return [_scale(x, f) for x in v]
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"a unit was given for the non-numeric value {v!r}")
    return v if f == 1.0 else v * f


def _convert(node, path, sources):
    if isinstance(node, dict) and "value" in node:
        if set(node) != {"value", "unit", "source"}:
            raise ValueError(f"{path}: an entry needs exactly value, unit and source")
        if not isinstance(node["source"], str) or not node["source"].strip():
            raise ValueError(f"{path}: empty source")
        sources[path] = node["source"]
        if node["unit"] is None:
            return node["value"]
        if node["unit"] not in UNITS:
            raise ValueError(f"{path}: unknown unit {node['unit']!r}")
        return _scale(node["value"], UNITS[node["unit"]])
    if isinstance(node, dict):
        return {k: _convert(v, f"{path}.{k}", sources) for k, v in node.items()}
    if isinstance(node, list):
        return [_convert(v, f"{path}.{i}", sources) for i, v in enumerate(node)]
    raise ValueError(f"{path}: expected an entry with value, unit and source, got {node!r}")


def load_preset(name):
    """Load a package preset by name, or a JSON file by path. A preset may extend another."""
    path = Path(name) if str(name).endswith(".json") else _HERE / f"{name}.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    out, sources = {}, {}
    if "extends" in raw:
        out = load_preset(raw["extends"])
        sources = out.pop("sources")
    for k, v in raw.items():
        if k in META:
            out[k] = v
            continue
        for s in [s for s in sources if s == k or s.startswith(k + ".")]:
            del sources[s]
        out[k] = _convert(v, k, sources)
    out["sources"] = sources
    return out
