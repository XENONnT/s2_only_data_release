r"""Convert the CNF training events of the analysis into the released format.

The analysis stores the training events as a pickled NumPy array of dicts,
one per large S2: ``c`` (its area [PE], x, y [cm]), ``x`` [n, 11] (the S2s
that follow it, see ``data/README.md``), ``n`` and ``run_id``; and the
photoionization rate of each run in a separate table (fields ``run_id`` and
``pi_rate``). As the analysis training does, this script appends the rate of
the run to ``c``. It writes the events with
:func:`s2only_ml.de_cnf.save_training_events` (float32), reloads the file and
checks it against the input.

    python tools/convert_cnf_training_events.py training_events.npy result.npy \
        data/de_cnf/training_events_sr1.npz

Loading the input unpickles it: only convert files you trust.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from s2only_ml.de_cnf import load_training_events, save_training_events  # noqa: E402


def convert(events_path, pi_rate_path, dst):
    events = np.load(events_path, allow_pickle=True)
    table = np.load(pi_rate_path, allow_pickle=True)
    pi_rate = {int(r): float(p) for r, p in zip(table["run_id"], table["pi_rate"])}
    missing = {int(e["run_id"]) for e in events} - set(pi_rate)
    if missing:
        raise ValueError(f"no photoionization rate for runs {sorted(missing)[:10]}")
    out = [
        {
            "c": np.append(np.asarray(e["c"], dtype=np.float64), pi_rate[int(e["run_id"])]),
            "x": np.asarray(e["x"]),
            "n": int(e["n"]),
            "run_id": int(e["run_id"]),
        }
        for e in events
    ]
    save_training_events(dst, out)

    back = load_training_events(dst)
    for a, b in zip(out, back, strict=True):
        if not (
            a["n"] == b["n"] == len(b["x"])
            and a["run_id"] == b["run_id"]
            and np.array_equal(a["c"].astype(np.float32), b["c"], equal_nan=True)
            and np.array_equal(a["x"].astype(np.float32), b["x"], equal_nan=True)
        ):
            raise RuntimeError(f"{dst} does not reproduce {events_path}")
    n_s2 = sum(e["n"] for e in out)
    print(f"wrote {dst}: {len(out)} large S2s from {len({e['run_id'] for e in out})} runs, {n_s2} following S2s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("events", help="training_events.npy of the analysis")
    parser.add_argument("pi_rate", help="table of the photoionization rate per run (run_id, pi_rate)")
    parser.add_argument("dst", help="output .npz")
    args = parser.parse_args()
    convert(args.events, args.pi_rate, args.dst)
