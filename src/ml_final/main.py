from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier


DATA_PATH = Path(__file__).resolve().parent / "data" / "train.csv"
RANDOM_STATE = 42
N_SPLITS = 5
TRAIN_FRACTIONS = (0.1, 0.25, 0.5, 1.0)
TEST_FRACTION = 0.2

identity_cols = [
    "male",
    "female",
    "transgender",
    "other_gender",
    "heterosexual",
    "homosexual_gay_or_lesbian",
    "bisexual",
    "other_sexual_orientation",
    "christian",
    "jewish",
    "muslim",
    "hindu",
    "buddhist",
    "atheist",
    "other_religion",
    "black",
    "white",
    "asian",
    "latino",
    "other_race_or_ethnicity",
    "physical_disability",
    "intellectual_or_learning_disability",
    "psychiatric_or_mental_illness",
    "other_disability",
]

configs = {
    "Naive Bayes": [
        {"alpha": 0.1},
        {"alpha": 0.5},
        {"alpha": 1.0},
    ],
    "Logistic Regression": [
        {"C": 0.1},
        {"C": 1.0},
        {"C": 10.0},
    ],
    "Shallow NN": [
        {"hidden_layer_sizes": (32,), "alpha": 0.0001},
        {"hidden_layer_sizes": (64,), "alpha": 0.0001},
        {"hidden_layer_sizes": (64,), "alpha": 0.001},
    ],
    "Deep NN": [
        {"hidden_layer_sizes": (64, 32), "alpha": 0.0001},
        {"hidden_layer_sizes": (64, 32, 16), "alpha": 0.0001},
        {"hidden_layer_sizes": (64, 32, 16), "alpha": 0.001},
    ],
}


def build_classifier(model_name, params):
    if model_name == "Naive Bayes":
        return MultinomialNB(alpha=params["alpha"])

    if model_name == "Logistic Regression":
        return LogisticRegression(
            C=params["C"],
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )

    if model_name in ("Shallow NN", "Deep NN"):
        return MLPClassifier(
            hidden_layer_sizes=params["hidden_layer_sizes"],
            alpha=params["alpha"],
            max_iter=30,
            early_stopping=True,
            random_state=RANDOM_STATE,
        )

    raise ValueError(f"Unknown model: {model_name}")


def setting_label(params):
    if "C" in params:
        return f"C={params['C']:g}"
    if "hidden_layer_sizes" in params:
        layers = "-".join(str(size) for size in params["hidden_layer_sizes"])
        return f"layers={layers}, alpha={params['alpha']:g}"
    return f"alpha={params['alpha']:g}"


def nested_stratified_subsets(train_indices, labels, fractions, random_state):
    rng = np.random.default_rng(random_state)
    class_indices = []

    for label in np.unique(labels[train_indices]):
        indices = train_indices[labels[train_indices] == label].copy()
        rng.shuffle(indices)
        class_indices.append(indices)

    subsets = {}
    for fraction in sorted(fractions):
        subsets[fraction] = np.concatenate(
            [
                indices[: max(1, round(len(indices) * fraction))]
                for indices in class_indices
            ]
        )
    return subsets


def split_train_test(data):
    labels = (data["target"].to_numpy() >= 0.5).astype(int)
    train_indices, test_indices = train_test_split(
        np.arange(len(data)),
        test_size=TEST_FRACTION,
        random_state=RANDOM_STATE,
        stratify=labels,
    )
    return (
        data.iloc[train_indices].reset_index(drop=True),
        data.iloc[test_indices].reset_index(drop=True),
    )


def mean_identity_group_auc(validation, labels, probabilities):
    scores = []
    for column in identity_cols:
        values = validation[column].to_numpy(dtype=float)
        group = np.isfinite(values) & (values >= 0.5)
        if np.unique(labels[group]).size == 2:
            scores.append(roc_auc_score(labels[group], probabilities[group]))
        else:
            scores.append(np.nan)
    return scores


def run_cross_validation(data):
    labels = (data["target"].to_numpy() >= 0.5).astype(int)
    if np.bincount(labels).min() < N_SPLITS:
        raise ValueError(
            f"Each class needs at least {N_SPLITS} rows for stratified "
            "cross-validation."
        )

    splitter = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    results = []

    for fold, (train_indices, validation_indices) in enumerate(
        splitter.split(np.zeros(len(labels)), labels),
        start=1,
    ):
        subsets = nested_stratified_subsets(
            train_indices,
            labels,
            TRAIN_FRACTIONS,
            RANDOM_STATE + fold,
        )
        validation = data.iloc[validation_indices]
        validation_labels = labels[validation_indices]

        for fraction in sorted(TRAIN_FRACTIONS):
            fraction_result_start = len(results)
            subset_indices = subsets[fraction]
            training = data.iloc[subset_indices]
            print(
                f"Fold {fold}/{N_SPLITS}, "
                f"{fraction:.0%} training data "
                f"({len(subset_indices):,} rows)"
            )

            vectorizer = TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                min_df=3,
                max_features=20_000,
                sublinear_tf=True,
            )
            train_features = vectorizer.fit_transform(training["comment_text"])
            validation_features = vectorizer.transform(validation["comment_text"])

            for model_name, param_list in configs.items():
                for params in param_list:
                    print(
                        f"Training {model_name} ({setting_label(params)}) "
                        f"on fold {fold}/{N_SPLITS} at {fraction:.0%} data",
                        flush=True,
                    )
                    model = build_classifier(model_name, params)
                    model.fit(train_features, labels[subset_indices])
                    probabilities = model.predict_proba(validation_features)[:, 1]
                    group_scores = mean_identity_group_auc(
                        validation,
                        validation_labels,
                        probabilities,
                    )

                    for identity, score in zip(identity_cols, group_scores):
                        results.append(
                            {
                                "fold": fold,
                                "fraction": fraction,
                                "train_size": len(subset_indices),
                                "model": model_name,
                                "setting": setting_label(params),
                                "identity": identity,
                                "group_auc": score,
                            }
                        )

            fold_fraction_scores = (
                pd.DataFrame(results[fraction_result_start:])
                .groupby(
                    [
                        "fold",
                        "fraction",
                        "train_size",
                        "model",
                        "setting",
                    ],
                    as_index=False,
                )
                .agg(mean_group_auc=("group_auc", "mean"))
            )
            print(
                f"\nValidation scores after fold {fold}/{N_SPLITS} "
                f"at {fraction:.0%} training data:",
                flush=True,
            )
            print(
                fold_fraction_scores.to_string(
                    index=False,
                    float_format=lambda score: f"{score:.4f}",
                ),
                flush=True,
            )

    return pd.DataFrame(results)


def summarize_folds(results):
    per_fold = (
        results.groupby(
            ["fold", "fraction", "model", "setting"],
            as_index=False,
        )
        .agg(
            mean_group_auc=("group_auc", "mean"),
            train_size=("train_size", "first"),
        )
    )
    summary = (
        per_fold.groupby(["model", "setting", "fraction"], as_index=False)
        .agg(
            mean_group_auc=("mean_group_auc", "mean"),
            std_group_auc=("mean_group_auc", "std"),
        )
    )
    return per_fold, summary


def select_best_settings(per_fold):
    best_scores = (
        per_fold[per_fold["fraction"] == max(TRAIN_FRACTIONS)]
        .groupby(["model", "setting"], as_index=False)
        .agg(
            mean_group_auc=("mean_group_auc", "mean"),
            std_group_auc=("mean_group_auc", "std"),
        )
    )
    best_by_model = (
        best_scores.loc[
            best_scores.groupby("model")["mean_group_auc"].idxmax()
        ]
        .set_index("model")
        .reindex(configs)
        .reset_index()
    )
    return best_by_model


def evaluate_test_set(training_data, test_data, best_by_model):
    training_labels = (training_data["target"].to_numpy() >= 0.5).astype(int)
    test_labels = (test_data["target"].to_numpy() >= 0.5).astype(int)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
        min_df=3,
        max_features=20_000,
        sublinear_tf=True,
    )
    train_features = vectorizer.fit_transform(training_data["comment_text"])
    test_features = vectorizer.transform(test_data["comment_text"])
    params_by_setting = {
        (model_name, setting_label(params)): params
        for model_name, param_list in configs.items()
        for params in param_list
    }

    scores = []
    for row in best_by_model.itertuples(index=False):
        params = params_by_setting[(row.model, row.setting)]
        print(
            f"Training final {row.model} ({row.setting}) "
            "on the full training split",
            flush=True,
        )
        model = build_classifier(row.model, params)
        model.fit(train_features, training_labels)
        probabilities = model.predict_proba(test_features)[:, 1]
        group_scores = np.asarray(
            mean_identity_group_auc(test_data, test_labels, probabilities)
        )
        valid_scores = group_scores[np.isfinite(group_scores)]
        scores.append(
            {
                "model": row.model,
                "setting": row.setting,
                "test_group_auc": (
                    float(valid_scores.mean()) if len(valid_scores) else np.nan
                ),
            }
        )

    test_scores = pd.DataFrame(scores)
    print("\nHeld-out test scores for CV-selected settings:")
    print(test_scores.to_string(index=False))
    return test_scores


def plot_results(results, per_fold, summary, best_by_model, test_scores):
    full_data = results[results["fraction"] == max(TRAIN_FRACTIONS)]

    print("\nBest setting per model at 100% training data (5-fold CV):")
    for row in best_by_model.itertuples(index=False):
        print(
            f"{row.model}: {row.setting}, "
            f"mean group AUC={row.mean_group_auc:.3f}"
        )

    # Keep the original per-identity, per-setting performance heatmap.
    model_names = list(configs)
    fig, axes = plt.subplots(
        2, 2, figsize=(12, 10), constrained_layout=True
    )
    for ax, model_name in zip(axes.flat, model_names):
        model_results = full_data[full_data["model"] == model_name]
        auc_table = (
            model_results.groupby(["identity", "setting"])["group_auc"]
            .mean()
            .unstack("setting")
            .reindex(identity_cols)
        )
        image = ax.imshow(
            auc_table,
            aspect="auto",
            interpolation="nearest",
            vmin=0,
            vmax=1,
            cmap="viridis",
        )
        ax.set_title(model_name)
        ax.set_xticks(np.arange(len(auc_table.columns)))
        ax.set_xticklabels(
            auc_table.columns,
            rotation=30,
            ha="right",
            fontsize=8,
        )
        ax.set_yticks(np.arange(len(auc_table.index)))
        ax.set_yticklabels(auc_table.index, fontsize=7)
        ax.set_xlabel("Parameter setting")

        for row_idx in range(auc_table.shape[0]):
            for col_idx in range(auc_table.shape[1]):
                score = auc_table.iloc[row_idx, col_idx]
                if pd.notna(score):
                    ax.text(
                        col_idx,
                        row_idx,
                        f"{score:.2f}",
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white" if score < 0.65 else "black",
                    )

    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Mean 5-fold validation group AUC",
    )
    plt.show()

    # Give each setting its own panel so similar curves do not overlap.
    setting_rows = [
        (model_name, setting_label(params))
        for model_name, param_list in configs.items()
        for params in param_list
    ]
    spread = summary["std_group_auc"].fillna(0)
    y_min = max(
        0,
        float((summary["mean_group_auc"] - spread).min()) - 0.015,
    )
    y_max = min(
        1,
        float((summary["mean_group_auc"] + spread).max()) + 0.015,
    )
    fig, axes = plt.subplots(
        len(configs),
        max(len(param_list) for param_list in configs.values()),
        figsize=(15, 12),
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    for ax, (model_name, setting) in zip(axes.flat, setting_rows):
        curve = summary[
            (summary["model"] == model_name)
            & (summary["setting"] == setting)
        ].sort_values("fraction")
        ax.errorbar(
            curve["fraction"] * 100,
            curve["mean_group_auc"],
            yerr=curve["std_group_auc"].fillna(0),
            marker="o",
            capsize=4,
            linewidth=1.8,
            color="steelblue",
        )
        ax.set(
            title=f"{model_name}\n{setting}",
            xlabel="Training data used (%)",
            xlim=(0, 105),
            ylim=(y_min, y_max),
            xticks=[fraction * 100 for fraction in TRAIN_FRACTIONS],
        )
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean identity-group ROC AUC")
    fig.suptitle(
        "Learning curves by model setting (mean ± 1 SD across folds; "
        "shared, zoomed y-axis)"
    )
    plt.show()

    best_by_model = best_by_model.sort_values("mean_group_auc")
    comparison = best_by_model.merge(
        test_scores,
        on=["model", "setting"],
        validate="one_to_one",
    )
    cv_fold_scores = per_fold[
        per_fold["fraction"] == max(TRAIN_FRACTIONS)
    ].merge(
        best_by_model[["model", "setting"]],
        on=["model", "setting"],
        validate="many_to_one",
    )
    positions = np.arange(len(comparison))
    bar_height = 0.36
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    cv_bars = ax.barh(
        positions - bar_height / 2,
        comparison["mean_group_auc"],
        height=bar_height,
        xerr=comparison["std_group_auc"].fillna(0),
        capsize=3,
        label="CV mean (±1 SD)",
        color="steelblue",
    )
    test_bars = ax.barh(
        positions + bar_height / 2,
        comparison["test_group_auc"],
        height=bar_height,
        label="Held-out test",
        color="darkorange",
    )
    for position, row in enumerate(comparison.itertuples(index=False)):
        fold_values = (
            cv_fold_scores[
                (cv_fold_scores["model"] == row.model)
                & (cv_fold_scores["setting"] == row.setting)
            ]
            .sort_values("fold")["mean_group_auc"]
            .to_numpy()
        )
        jitter = np.linspace(
            -bar_height * 0.25,
            bar_height * 0.25,
            len(fold_values),
        )
        ax.scatter(
            fold_values,
            np.full(len(fold_values), positions[position] - bar_height / 2)
            + jitter,
            marker="o",
            facecolors="white",
            edgecolors="black",
            linewidths=1,
            s=32,
            zorder=5,
            label="Individual CV fold scores" if position == 0 else None,
        )
    ax.set(
        title="CV and held-out test scores for CV-selected settings",
        xlabel="Mean identity-group ROC AUC",
        xlim=(0, 1.08),
    )
    ax.set_yticks(
        positions,
        labels=[
            f"{row.model} ({row.setting})"
            for row in comparison.itertuples(index=False)
        ],
    )
    ax.bar_label(cv_bars, fmt="%.3f", padding=3, fontsize=8)
    ax.bar_label(test_bars, fmt="%.3f", padding=3, fontsize=8)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.01, 0.5),
        frameon=False,
        fontsize=10,
    )
    ax.grid(axis="x", alpha=0.3)
    plt.show()

    test_plot = test_scores.sort_values("test_group_auc")
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    test_bars = ax.barh(
        test_plot["model"],
        test_plot["test_group_auc"],
        color="darkorange",
    )
    ax.set(
        title="Held-out test scores for CV-selected settings",
        xlabel="Mean identity-group ROC AUC",
        xlim=(0, 1.08),
    )
    ax.set_yticks(
        np.arange(len(test_plot)),
        labels=[
            f"{row.model} ({row.setting})"
            for row in test_plot.itertuples(index=False)
        ],
    )
    ax.bar_label(test_bars, fmt="%.3f", padding=4)
    ax.grid(axis="x", alpha=0.3)
    plt.show()


def main():
    columns = ["comment_text", "target", *identity_cols]
    data = pd.read_csv(DATA_PATH, usecols=columns)
    data["comment_text"] = (
        data["comment_text"].fillna("").astype(str).str.strip()
    )

    training_data, test_data = split_train_test(data)
    print(
        f"Reserved {len(test_data):,} rows ({TEST_FRACTION:.0%}) "
        "for the held-out test set."
    )

    results = run_cross_validation(training_data)
    per_fold, summary = summarize_folds(results)
    best_by_model = select_best_settings(per_fold)
    test_scores = evaluate_test_set(training_data, test_data, best_by_model)
    print("\nCross-validation scores by model, setting, and training size:")
    print(summary.to_string(index=False))
    plot_results(results, per_fold, summary, best_by_model, test_scores)


if __name__ == "__main__":
    main()
