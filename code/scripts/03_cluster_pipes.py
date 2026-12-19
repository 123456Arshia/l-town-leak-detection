"""Derive pipe signatures from step 02 and cluster the pipes.

Writes networks/clusters.csv, the pipe signatures and hydraulic diagnostics.
Optional EPANET comparisons check the diameter-squared and endpoint
approximations used in the analysis. They do not determine the clusters.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from leakml.hydraulics import cluster_pipes  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        help="use the same original course bundle passed to step 02")
    parser.add_argument("--skip-diagnostic-simulations", action="store_true",
                        help="omit the extra diameter and pipe-midpoint checks")
    args = parser.parse_args()
    cluster_pipes(args.input, not args.skip_diagnostic_simulations)


if __name__ == "__main__":
    main()
