# Model training-size experiment

Run the five-fold cross-validation experiment from the repository root:

```sh
uv run ml-final
```

The script first reserves a stratified 20% holdout test set. It evaluates all
configured model settings with five-fold cross-validation on the remaining
80%, using 10%, 25%, 50%, and 100% of each fold's training split. Smaller
training subsets are nested within larger ones, and TF-IDF is fit independently
on each training subset to avoid validation leakage. After CV selects one
setting per model, each selected model is refit on the full 80% training split
and scored once on the untouched test set.

After each fold/training-size batch completes, the script immediately prints
the validation scores for every model setting and the number of training rows.
It also plots CV learning curves, per-identity CV performance at the full
training fraction, and CV-versus-test scores for the selected settings. The
full run trains 240 CV model fits plus four final holdout-test fits.