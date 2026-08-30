"""Download and unpack every dataset.

Sources:
  BBCSport, BBC, BBC4   http://mlg.ucd.ie/files/datasets/segment.zip
  3Sources              http://mlg.ucd.ie/files/datasets/3sources.zip
  Handwritten (mfeat)   https://archive.ics.uci.edu/static/public/72/
  Ionosphere            https://archive.ics.uci.edu/ml/machine-learning-databases/
  Breast Cancer         bundled with scikit-learn llibrary
"""
import sys

sys.path.insert(0, __file__.rsplit("scripts", 1)[0])

from config import ensure_dirs
from data import dataset_summary, load_development, load_raw


def main():
    ensure_dirs()
    print("Downloading the five multi-view benchmarks ...")
    raw = load_raw()
    print()
    print(dataset_summary(raw).to_string(index=False))

    print("\nDownloading the development datasets ...")
    dev = load_development()
    for name, (X, y) in dev.items():
        import numpy as np
        print(f"  {name:14s} n={len(y):5d}  d={X.shape[1]:3d}  "
              f"K={len(np.unique(y))}")

    print("\nAll datasets present.")


if __name__ == "__main__":
    main()
