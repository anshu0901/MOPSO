"""Model construction and cross-validated scoring (accuracy, precision, recall, F1; macro averaged)."""
import warnings
import numpy as np
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ACTIVATIONS = ["relu", "tanh", "logistic"]  # logistic = sigmoid
KERNELS = ["rbf", "linear", "poly"]          # SVM analogue of the activation choice
H_MIN, H_MAX = 10, 150                       # hidden-neuron search range (assumption, see README)


def make_model(kind, h, a, seed, max_iter):
    """kind='ann': h hidden neurons, activation a. kind='svm': C from h (log scale), kernel from a."""
    if kind == "ann":
        est = MLPClassifier(hidden_layer_sizes=(int(h),), activation=ACTIVATIONS[int(a)],
                            max_iter=max_iter, random_state=seed)
    else:
        c = 10 ** (-1 + 4 * (h - H_MIN) / (H_MAX - H_MIN))  # 0.1 .. 1000
        est = SVC(C=c, kernel=KERNELS[int(a)], max_iter=200000, random_state=seed)
    # preprocessing is fitted on the training part only (no leakage)
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), est)


def splitter(y, k, seed):
    """Stratified k-fold; falls back to fewer folds / plain KFold when a class is too small."""
    min_class = np.bincount(y).min()
    if min_class >= 2:
        return StratifiedKFold(n_splits=int(min(k, min_class)), shuffle=True, random_state=seed)
    return KFold(n_splits=k, shuffle=True, random_state=seed)


def metrics(y_true, y_pred):
    return np.array([
        accuracy_score(y_true, y_pred),
        precision_score(y_true, y_pred, average="macro", zero_division=0),
        recall_score(y_true, y_pred, average="macro", zero_division=0),
        f1_score(y_true, y_pred, average="macro", zero_division=0),
    ])


def cv_metrics(X, y, kind, h, a, k, seed, max_iter):
    """Mean [acc, prec, rec, f1] over k inner folds."""
    model = make_model(kind, h, a, seed, max_iter)
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for tr, va in splitter(y, k, seed).split(X, y):
            m = clone(model).fit(X[tr], y[tr])
            out.append(metrics(y[va], m.predict(X[va])))
    return np.mean(out, axis=0)


def fit_test(Xtr, ytr, Xte, yte, kind, h, a, seed, max_iter):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        m = make_model(kind, h, a, seed, max_iter).fit(Xtr, ytr)
    return metrics(yte, m.predict(Xte))
