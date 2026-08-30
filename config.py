
import os

import numpy as np

QUICK = os.environ.get("MGFBLS_QUICK", "0") == "1"   # 1 seed, smoke test only
NF = 10                                              # folds per repeat
SEEDS = [42] if QUICK else [42, 17, 91]              # repeats
SEED = 42                                            # base seed for model internals

LAM_GRID = np.logspace(-6, 3, 40)   # ridge path: 40 log-spaced values in [1e-6, 1e3]
FCM_ITERS = 60                      # FCM max iterations
FCM_TOL = 1e-5                      # FCM convergence tol (max |centre displacement|)
FCM_M = 2.0                         # fuzziness
SVD_DIMS = 100                      # truncated SVD components for text views
PCA_DIMS = 200                      # PCA components for wide dense views

# 'fold'   = ViewPrep fitted inside each training fold (CORRECT, the default)
# 'global' = fitted once on all data (leaky; exists only for scripts/run_leakage.py)
PREP_MODE = "fold"


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "datasets")
RESULTS_DIR = os.path.join(ROOT, "results")
FIGURES_DIR = os.path.join(ROOT, "figures")


def ensure_dirs():
    for d in (DATA_DIR, RESULTS_DIR, FIGURES_DIR):
        os.makedirs(d, exist_ok=True)


def environment():
    """The environment description that goes into the reproducibility statement."""
    import platform
    import sys

    import scipy
    import sklearn

    env = dict(python=sys.version.split()[0], numpy=np.__version__,
               scipy=scipy.__version__, sklearn=sklearn.__version__,
               platform=platform.platform(), processor=platform.processor() or "n/a",
               cpu_count=os.cpu_count())
    try:
        import torch
        env["torch"] = torch.__version__
        env["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        env["torch"] = "not installed"
        env["device"] = "cpu"
    return env


def protocol_string():
    return (f"stratified {NF}-fold CV x {len(SEEDS)} seeds {SEEDS} "
            f"= {NF * len(SEEDS)} fold-evaluations per method per dataset")
