"""Validate the supplied hydraulic model and simulate the baseline and junction leaks.

The EPANET runs are saved in networks/artifacts/hydraulics/node_simulation_cache.npz
for the pipe-clustering step. A matching cache is reused.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leakml.hydraulics import run_junction_simulations  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        help="use an original course bundle with network/L-TOWN_Model.inp and historical_2018/")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run_junction_simulations(args.input, args.workers)


if __name__ == "__main__":
    main()
