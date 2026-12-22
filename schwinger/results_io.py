"""Write v2 results as JSON with the provenance needed to rerun them."""
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2_DIR = os.path.join(ROOT, "results", "v2")


PACKAGES = ("numpy", "scipy", "physics-tenpy", "ffsim", "qiskit", "qiskit-aer")

# Attached to every v2 result file.
CONVENTION_NOTES = [
    "Site origin n=0 (zero background on the first site). Energies at odd N and K != 0 "
    "depend on this choice; odd N at K=0 and all even-N neutral energies do not.",
    "Lattice mass m_lat = 0 corresponds to continuum m/g = 1/(4 sqrt(x)) for N_f = 2, "
    "from m_lat = m - N_f g^2 a/8 (Dempsey et al., PRR 4, 043133).",
]


def _version(pkg):
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def _code_sha256(script):
    """Hash of the script and the schwinger modules it imported (line endings
    normalized; this file excluded), so a result can be matched to its code even
    before that code is committed."""
    files = {os.path.abspath(script)}
    for name, mod in list(sys.modules.items()):
        if name.startswith("schwinger.") and name != __name__ and getattr(mod, "__file__", None):
            files.add(os.path.abspath(mod.__file__))
    h = hashlib.sha256()
    for path in sorted(files, key=os.path.basename):
        with open(path, "rb") as f:
            h.update(f.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def cache_dir(name, script):
    d = os.path.join(ROOT, ".cache", "v2", f"{name}-{_code_sha256(script)[:12]}")
    os.makedirs(d, exist_ok=True)
    return d


def cached(name, script, key, compute):
    """Resume cache for long sweeps: return the stored result for `key`, or compute
    and store it.  Entries live in .cache/v2/<code hash>/, so any code change starts
    afresh; the published files are always written from these by save_v2."""
    path = os.path.join(cache_dir(name, script), key + ".json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    out = json.loads(json.dumps(compute(), default=_plain))
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(out, f)
    os.replace(path + ".tmp", path)
    return out


def _git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def _plain(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_v2(name, script, parameters, data, seeds, uncertainty):
    """Write results/v2/<name>.json and return its path.

    seeds: every random seed used, or None if the computation uses none.
    uncertainty: how error bars were obtained, or why there are none.
    """
    os.makedirs(V2_DIR, exist_ok=True)
    meta = dict(script=os.path.relpath(os.path.abspath(script), ROOT).replace(os.sep, "/"),
                git_commit=_git("rev-parse", "HEAD"), code_sha256=_code_sha256(script),
                python=platform.python_version(), platform=platform.system(),
                packages={p: _version(p) for p in PACKAGES if _version(p)},
                conventions=CONVENTION_NOTES,
                parameters=parameters, seeds=seeds, uncertainty=uncertainty)
    path = os.path.join(V2_DIR, name + ".json")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(dict(meta=meta, data=data), f, indent=2, default=_plain)
        f.write("\n")
    return path
