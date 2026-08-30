
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from baselines import (BestSingleView, CCASVM, ConcatWrap, EFBLS, FBLS,
                        RSMBLS, StandardBLS)
from config import SEED
from core import MVMGFBLS
from neural import neural_zoo

__all__ = ["build_zoo", "CLASSICAL_NAMES", "OURS", "REFERENCE_BASELINE"]

OURS = "MG-FBLS (ours)"
#: The baseline the paper's paired test compares against (Section 5.4).
REFERENCE_BASELINE = "Concat + FBLS"


def build_zoo(include_neural=True):

    zoo = {
        OURS:                lambda: MVMGFBLS(hp=dict(c=10, scales=(0.5, 1.0, 2.0))),
        "MG-FBLS + stack":   lambda: MVMGFBLS(hp=dict(c=10, scales=(0.5, 1.0, 2.0)),
                                              use_stack=True),
        "Best single view":  lambda: BestSingleView(),
        "CCA + SVM":         lambda: CCASVM(),
        "Concat + SVM-RBF":  lambda: ConcatWrap(lambda: SVC(kernel="rbf", C=10)),
        "Concat + MLP":      lambda: ConcatWrap(lambda: MLPClassifier(
                                        (128, 128), max_iter=500, random_state=SEED)),
        "Concat + RF":       lambda: ConcatWrap(lambda: RandomForestClassifier(
                                        300, random_state=SEED)),
        "Concat + LogReg":   lambda: ConcatWrap(lambda: LogisticRegression(max_iter=2000)),
        "Concat + BLS":      lambda: ConcatWrap(lambda: StandardBLS()),
        "Concat + FBLS":     lambda: ConcatWrap(lambda: FBLS()),
        "Concat + E-FBLS":   lambda: ConcatWrap(lambda: EFBLS()),
        "RSM-BLS":           lambda: RSMBLS(),
    }
    if include_neural:
        zoo.update(neural_zoo())
    return zoo


CLASSICAL_NAMES = list(build_zoo(include_neural=False))
