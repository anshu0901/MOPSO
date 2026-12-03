> **Status of this code (please read).** This is an independent re-implementation of the method described in the
> MOQPSO-ANN classification paper, written from the paper's text. It is **not** the code that produced the paper's
> tables, and it does **not** follow the paper's full protocol in the runs reported here (small budgets: 3x3-fold CV,
> 8 particles x 8 iterations, one seed; Spambase not included in the tuned run). **Its results do not reproduce the
> paper's accuracy tables** (only Zoo and Breast are close; German, Yeast and Arrhythmia are far below the paper's
> numbers) and, in the equal-budget comparison, MOQPSO is not clearly better than MOPSO, GWO or ACO.
> See `results/fair_report.txt` (tuned equal-budget comparison) and `results/report.txt` (first quick run).
> Several settings the paper does not state (hidden-size range, beta schedule, SVM tuning, averaging) are my
> assumptions and are listed below.

# MOQPSO-ANN: classification with ANN architecture search

Python implementation of the method described in the paper "MOPSO (classification)": a Multi-Objective
Quantum-behaved PSO (MOQPSO) chooses the hidden-layer size and activation function of an ANN, compared with
GWO, ACO and MOPSO, each tuning an ANN and an SVM, on six UCI datasets.

## Run

```
pip install -r requirements.txt
python -m moqpso_ann.data                         # downloads/checks the 6 datasets into ./data
python run_experiments.py --preset quick          # small budget, finishes in about an hour on one CPU
python make_report.py                             # tables + comparison with the paper
```
Presets (`--preset`): `quick` (3x3-fold CV, 6 particles, 5 iterations), `medium` (5x3, 15, 20),
`paper` (10x10-fold CV, 75 particles, 100 iterations; use `--n-jobs` to parallelise outer folds).
Any value can be overridden (`--outer --inner --pop --iters --max-iter --seed`).
Results are saved after each (dataset, optimizer, classifier) and a re-run resumes where it stopped.

## Datasets (downloaded from archive.ics.uci.edu)
Arrhythmia (452x279, 13 classes), Breast Cancer Wisconsin original (699 rows, sample id dropped, 9 features),
German credit (1000 rows, 24 attributes, one-hot encoded to 61 columns), Spambase (4601x57), Yeast (1484 rows,
8 features, protein name dropped), Zoo (101x16, animal name dropped). The downloaded files are in `data/`.

## Method as implemented
- Particle = [hidden neurons H in 10..150, activation in {ReLU, tanh, sigmoid}]; one hidden layer (sklearn MLP).
- Objectives (all maximised): accuracy, macro precision, macro recall, macro F1, averaged over inner CV folds.
- MOQPSO: velocity with c1=1.5, c2=2.5, w=0.7 plus the quantum move
  y = pbest +/- beta |gbest - pbest| ln(1/u), x = y + v, beta falling 1.0 to 0.5. Leader (gbest) is picked from a
  Pareto archive by crowding-distance tournament; the final architecture is the archive member with highest accuracy.
- MOPSO: same loop with the classical update only. GWO and ACO (ACO_R) optimise accuracy only.
- SVM variant: the same two numbers are mapped to C (0.1..1000, log scale) and kernel (rbf, linear, poly).
- Nested CV: outer test folds are never seen by the search; imputation and scaling are fitted on training data only.

## Choices the paper does not fix (my assumptions, change them in the code if yours differ)
H range 10..150 (chosen so the paper's reported sizes 93..120 fit), beta schedule, inertia weight 0.7,
archive size 20, how the SVM is "tuned", macro averaging, MLP max_iter (100 quick / 200 paper), seeds.
The paper's text also mentions softmax among activations; it is not a hidden-layer activation, so it is left out
(the methodology section lists ReLU, tanh, sigmoid).
Because candidates are cached, at most 423 distinct (H, activation) pairs are ever trained per outer fold.

## Fair-protocol comparison (run_fair.py)
`python run_fair.py --datasets zoo breast arrhythmia german yeast --outer 3 --pop 8 --iters 8 --max-iter 100 --reps 1`
then `python make_fair_report.py`. All four optimizers get the same folds, the same budget (8 particles x 8 iterations),
a shared score cache per outer fold, and the same tuning effort (3 hyper-parameter settings each, picked by inner
validation accuracy only). Results: results/fair_summary.csv and results/fair_report.txt. Spambase was not part of
this run (slow); run it yourself with `--datasets spambase`. Raise `--outer 10 --inner 10 --pop 75 --iters 100 --reps 5`
for the paper-size protocol (needs hours on a multi-core PC).
