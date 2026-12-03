"""Accuracy (%) from Table 'Accuracy' in the paper (main.tex), used only to compare against our re-run."""
PAPER_ACC = {  # dataset: {optimizer: {classifier: acc}}
    "arrhythmia": {"GWO": {"svm": 52.4, "ann": 62.5}, "ACO": {"svm": 48.5, "ann": 68.7}, "MOPSO": {"svm": 58.5, "ann": 65.1}, "MOQPSO": {"svm": 82.3, "ann": 83.5}},
    "breast":     {"GWO": {"svm": 63.8, "ann": 92.3}, "ACO": {"svm": 67.5, "ann": 93.5}, "MOPSO": {"svm": 60.2, "ann": 64.2}, "MOQPSO": {"svm": 84.7, "ann": 95.4}},
    "german":     {"GWO": {"svm": 46.7, "ann": 86.4}, "ACO": {"svm": 71.4, "ann": 72.3}, "MOPSO": {"svm": 64.6, "ann": 62.5}, "MOQPSO": {"svm": 80.4, "ann": 93.3}},
    "spambase":   {"GWO": {"svm": 63.2, "ann": 63.5}, "ACO": {"svm": 54.4, "ann": 78.6}, "MOPSO": {"svm": 45.5, "ann": 64.5}, "MOQPSO": {"svm": 96.2, "ann": 84.5}},
    "yeast":      {"GWO": {"svm": 80.2, "ann": 85.5}, "ACO": {"svm": 64.6, "ann": 63.5}, "MOPSO": {"svm": 95.6, "ann": 92.3}, "MOQPSO": {"svm": 54.6, "ann": 94.2}},
    "zoo":        {"GWO": {"svm": 67.8, "ann": 78.5}, "ACO": {"svm": 67.5, "ann": 72.4}, "MOPSO": {"svm": 42.48, "ann": 63.8}, "MOQPSO": {"svm": 92.4, "ann": 93.8}},
}
PAPER_BEST = {  # MOQPSO + ANN: (hidden size, activation)
    "arrhythmia": (100, "tanh"), "breast": (110, "relu"), "german": (100, "logistic"),
    "spambase": (103, "relu"), "yeast": (93, "relu"), "zoo": (120, "logistic"),
}
