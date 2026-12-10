"""Convert a calibration sample of the S2 pattern analysis into the released format.

The analysis notebooks keep calibration events as a structured NumPy array.
This script keeps every field, except that ``s2_area_per_channel`` (494
channels) becomes ``top_pattern``, its first 253 columns (PE of the top-array
channels), as the training notebooks take it. It writes a compressed
``.npz``, reloads it and checks it against the input.

    python tools/convert_pattern_sample.py df_kr.npy data/s2_pattern/kr83m_sr0.npz

Loading the input may unpickle it: only convert files you trust.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from s2only_ml.constants import N_TOP_PMTS  # noqa: E402
from s2only_ml.npz import npz_path  # noqa: E402


def convert(src, dst):
    events = np.load(src, allow_pickle=True)
    out = {}
    for name in events.dtype.names:
        if name == "s2_area_per_channel":
            out["top_pattern"] = np.ascontiguousarray(events[name][:, :N_TOP_PMTS])
        elif name == "run_id":
            out[name] = np.asarray(events[name]).astype(np.int64)  # stored as text in some files
        else:
            out[name] = np.ascontiguousarray(events[name])
    np.savez_compressed(npz_path(dst), **out)
    with np.load(npz_path(dst), allow_pickle=False) as back:
        for key, value in out.items():
            if not np.array_equal(back[key], value, equal_nan=True):
                raise RuntimeError(f"{dst}: {key} does not reproduce {src}")
    runs = f" from {len(np.unique(out['run_id']))} runs" if "run_id" in out else ""
    print(f"wrote {npz_path(dst)}: {len(out['time'])} events{runs}, fields {sorted(out)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("src", help="structured .npy of calibration events")
    parser.add_argument("dst", help="output .npz")
    args = parser.parse_args()
    convert(args.src, args.dst)
