"""Repository-relative paths used by inference and the experiment pipeline."""
from __future__ import annotations

from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
ROOT = CODE.parent
NETWORKS = ROOT / "networks"
DOCS = ROOT / "docs"

# ----------------------------------------------------------------- inputs and root deliverables
INPUT = ROOT / "data"
DATA = INPUT / "historical_2018"
NETWORK_MODEL = NETWORKS / "L-TOWN_Model.inp"
CLUSTERS = NETWORKS / "clusters.csv"
PREDICT = CODE / "predict.py"
TESTS = CODE / "tests"
SCRIPTS = CODE / "scripts"
TOOLS = CODE / "tools"

# ----------------------------------------------------------------- trained artifacts
ARTIFACTS = NETWORKS / "artifacts"
FINAL = ARTIFACTS / "final"                       # the frozen, delivered pair
CANDIDATES = ARTIFACTS / "candidates"             # the six development candidates
HYDRAULIC_ARTIFACTS = ARTIFACTS / "hydraulics"    # simulation cache and signatures
EXPERIMENTS = ARTIFACTS / "experiments"           # synthetic-only transfer experiment
MODEL = FINAL / "model.joblib"
DETECTOR_MODEL = FINAL / "detector.joblib"
LOCALIZER_MODEL = FINAL / "localizer.joblib"
WEIGHTS = FINAL / "weights.npz"
PREPROCESSING = FINAL / "preprocessing.joblib"
SELECTION = FINAL / "selection.json"
SIGNATURES = HYDRAULIC_ARTIFACTS / "signatures.npz"
NODE_CACHE = HYDRAULIC_ARTIFACTS / "node_simulation_cache.npz"
SYNTHETIC_ONLY_MODEL = EXPERIMENTS / "synthetic_only_localizer.joblib"

# ----------------------------------------------------------------- results, one folder per brief section
RESULTS = DOCS / "results"
PROBLEM = RESULTS / "01_problem"          # data audit, hydraulics, clustering, observability
METHODS = RESULTS / "02_methods"          # protocol, candidates, baseline, comparison
HOLDOUT = RESULTS / "03_selection"        # frozen pair on the local holdout
ASSUMPTION = RESULTS / "04_assumption"    # synthetic-only transfer and signature consistency
PREPARATION = RESULTS / "05_preparation"  # forecast, validation and document build records
BASELINE_DIR = METHODS / "baseline"
CANDIDATES_DIR = METHODS / "candidates"


def candidate_dir(name: str) -> Path:
    """Development records of one candidate design (development.json, alarm_grid.csv, ...)."""
    return CANDIDATES_DIR / name


def candidate_model(name: str) -> Path:
    return CANDIDATES / f"{name}.joblib"


# ----------------------------------------------------------------- figures and documents
FIGURES = DOCS / "figures"
RESULT_DIRS = (PROBLEM, METHODS, BASELINE_DIR, CANDIDATES_DIR, HOLDOUT, ASSUMPTION, PREPARATION)
ARTIFACT_DIRS = (FINAL, CANDIDATES, HYDRAULIC_ARTIFACTS, EXPERIMENTS)


def ensure_layout() -> None:
    for folder in (*RESULT_DIRS, *ARTIFACT_DIRS, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)


def relative(path: Path | str) -> str:
    """A path as written in reports and manifests: relative to the package root, POSIX style."""
    return Path(path).resolve().relative_to(ROOT).as_posix()
