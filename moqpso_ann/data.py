"""Loads the six UCI benchmark datasets. Files are downloaded once into ./data and reused."""
import os
import urllib.request
import numpy as np
import pandas as pd

BASE = "https://archive.ics.uci.edu/ml/machine-learning-databases/"
FILES = {
    "arrhythmia": ("arrhythmia/arrhythmia.data", "arrhythmia.data"),
    "breast": ("breast-cancer-wisconsin/breast-cancer-wisconsin.data", "breast-cancer-wisconsin.data"),
    "german": ("statlog/german/german.data", "german.data"),
    "spambase": ("spambase/spambase.data", "spambase.data"),
    "yeast": ("yeast/yeast.data", "yeast.data"),
    "zoo": ("zoo/zoo.data", "zoo.data"),
}
DATASETS = list(FILES)
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def _path(name):
    url, fname = FILES[name]
    os.makedirs(DATA_DIR, exist_ok=True)
    p = os.path.join(DATA_DIR, fname)
    if not os.path.exists(p):
        print(f"downloading {name} from UCI ...")
        urllib.request.urlretrieve(BASE + url, p)
    return p


def load_dataset(name):
    """Return X (float array, may contain NaN) and y (int labels)."""
    p = _path(name)
    if name == "arrhythmia":
        df = pd.read_csv(p, header=None, na_values="?")
        X, y = df.iloc[:, :-1], df.iloc[:, -1]
    elif name == "breast":
        df = pd.read_csv(p, header=None, na_values="?")
        X, y = df.iloc[:, 1:-1], df.iloc[:, -1]  # drop sample id
    elif name == "german":
        df = pd.read_csv(p, header=None, sep=r"\s+")
        X, y = pd.get_dummies(df.iloc[:, :-1], dtype=float), df.iloc[:, -1]
    elif name == "spambase":
        df = pd.read_csv(p, header=None)
        X, y = df.iloc[:, :-1], df.iloc[:, -1]
    elif name == "yeast":
        df = pd.read_csv(p, header=None, sep=r"\s+")
        X, y = df.iloc[:, 1:-1], df.iloc[:, -1]  # drop protein name
    elif name == "zoo":
        df = pd.read_csv(p, header=None)
        X, y = df.iloc[:, 1:-1], df.iloc[:, -1]  # drop animal name
    else:
        raise KeyError(name)
    y = pd.factorize(y)[0]
    return X.to_numpy(dtype=float), y.astype(int)


if __name__ == "__main__":
    for d in DATASETS:
        X, y = load_dataset(d)
        print(f"{d:11s} instances={X.shape[0]:5d} features={X.shape[1]:4d} classes={len(np.unique(y))}")
