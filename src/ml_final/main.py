from contextlib import ExitStack
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from tqdm.auto import tqdm


DATA_PATH = Path(__file__).resolve().parent / "data" / "train.csv"
RANDOM_STATE = 42
N_SPLITS = 5
TRAIN_FRACTIONS = (0.1, 0.25, 0.5, 1.0)
TEST_FRACTION = 0.2
CLASSIFICATION_THRESHOLD = 0.5
METRICS = ("auc", "ap", "precision", "recall", "f1")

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
            batch_size=512,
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


def calculate_metrics(labels, probabilities):
    predictions = (probabilities >= CLASSIFICATION_THRESHOLD).astype(int)
    has_both_classes = np.unique(labels).size == 2
    has_positive = np.any(labels == 1)
    return {
        "auc": (
            roc_auc_score(labels, probabilities) if has_both_classes else np.nan
        ),
        "ap": (
            average_precision_score(labels, probabilities)
            if has_positive
            else np.nan
        ),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
    }


def evaluate_metrics(validation, labels, probabilities):
    overall_metrics = calculate_metrics(labels, probabilities)
    group_scores = {metric: [] for metric in METRICS}
    identity_scores = []
    for column in identity_cols:
        values = validation[column].to_numpy(dtype=float)
        group = np.isfinite(values) & (values >= 0.5)
        if np.unique(labels[group]).size == 2:
            metrics = calculate_metrics(labels[group], probabilities[group])
            for metric in METRICS:
                group_scores[metric].append(metrics[metric])
        else:
            metrics = {metric: np.nan for metric in METRICS}
        identity_scores.append(metrics)

    averages = {
        f"mean_group_{metric}": (
            float(np.nanmean(scores)) if np.isfinite(scores).any() else np.nan
        )
        for metric, scores in group_scores.items()
    }
    overall = {f"overall_{metric}": value for metric, value in overall_metrics.items()}
    return {**overall, **averages}, identity_scores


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

    with ExitStack() as progress_stack:
        progress_bars = {}
        position = 0
        for model_name, param_list in configs.items():
            for params in param_list:
                setting = setting_label(params)
                progress_bars[(model_name, setting)] = progress_stack.enter_context(
                    tqdm(
                        total=N_SPLITS * len(TRAIN_FRACTIONS),
                        desc=f"{model_name} ({setting})",
                        position=position,
                        unit="fit",
                        dynamic_ncols=True,
                    )
                )
                position += 1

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

                vectorizer = TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=3,
                    max_features=20_000,
                    sublinear_tf=True,
                )
                train_features = vectorizer.fit_transform(training["comment_text"])
                validation_features = vectorizer.transform(
                    validation["comment_text"]
                )

                for model_name, param_list in configs.items():
                    for params in param_list:
                        progress = progress_bars[
                            (model_name, setting_label(params))
                        ]
                        progress.set_postfix(
                            fold=f"{fold}/{N_SPLITS}",
                            data=f"{fraction:.0%}",
                            model=model_name,
                            setting=setting_label(params),
                            rows=f"{len(subset_indices):,}",
                            refresh=True,
                        )
                        model = build_classifier(model_name, params)
                        model.fit(train_features, labels[subset_indices])
                        probabilities = model.predict_proba(
                            validation_features
                        )[:, 1]
                        aggregate_metrics, group_scores = evaluate_metrics(
                            validation,
                            validation_labels,
                            probabilities,
                        )

                        for identity, scores in zip(identity_cols, group_scores):
                            results.append(
                                {
                                    "fold": fold,
                                    "fraction": fraction,
                                    "train_size": len(subset_indices),
                                    "model": model_name,
                                    "setting": setting_label(params),
                                    "identity": identity,
                                    **{
                                        f"group_{metric}": score
                                        for metric, score in scores.items()
                                    },
                                    **aggregate_metrics,
                                }
                            )
                        progress.update()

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
                    .agg(
                        **{
                            f"mean_group_{metric}": (
                                f"group_{metric}",
                                "mean",
                            )
                            for metric in METRICS
                        },
                        **{
                            f"overall_{metric}": (
                                f"overall_{metric}",
                                "first",
                            )
                            for metric in METRICS
                        },
                    )
                )
                tqdm.write(
                    f"\nValidation scores after fold {fold}/{N_SPLITS} "
                    f"at {fraction:.0%} training data:"
                )
                tqdm.write(
                    fold_fraction_scores.to_string(
                        index=False,
                        float_format=lambda score: f"{score:.4f}",
                    )
                )

    return pd.DataFrame(results)


def summarize_folds(results):
    fold_aggregations = {
        "train_size": ("train_size", "first"),
        **{
            f"mean_group_{metric}": (f"group_{metric}", "mean")
            for metric in METRICS
        },
        **{
            f"overall_{metric}": (f"overall_{metric}", "first")
            for metric in METRICS
        },
    }
    per_fold = (
        results.groupby(
            ["fold", "fraction", "model", "setting"],
            as_index=False,
        )
        .agg(**fold_aggregations)
    )
    fold_metric_columns = [
        *(f"mean_group_{metric}" for metric in METRICS),
        *(f"overall_{metric}" for metric in METRICS),
    ]
    summary_aggregations = {
        column: (column, "mean") for column in fold_metric_columns
    }
    summary_aggregations.update(
        {
            f"std_{column.removeprefix('mean_')}": (column, "std")
            for column in fold_metric_columns
        }
    )
    summary = (
        per_fold.groupby(["model", "setting", "fraction"], as_index=False)
        .agg(**summary_aggregations)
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
    with ExitStack() as progress_stack:
        progress_bars = {
            (row.model, row.setting): progress_stack.enter_context(
                tqdm(
                    total=1,
                    desc=f"Test: {row.model} ({row.setting})",
                    position=position,
                    unit="fit",
                    dynamic_ncols=True,
                )
            )
            for position, row in enumerate(best_by_model.itertuples(index=False))
        }
        for row in best_by_model.itertuples(index=False):
            params = params_by_setting[(row.model, row.setting)]
            progress = progress_bars[(row.model, row.setting)]
            progress.set_postfix(
                model=row.model,
                setting=row.setting,
                refresh=True,
            )
            model = build_classifier(row.model, params)
            model.fit(train_features, training_labels)
            probabilities = model.predict_proba(test_features)[:, 1]
            aggregate_metrics, _ = evaluate_metrics(
                test_data,
                test_labels,
                probabilities,
            )
            scores.append(
                {
                    "model": row.model,
                    "setting": row.setting,
                    **{
                        f"test_group_{metric}": aggregate_metrics[
                            f"mean_group_{metric}"
                        ]
                        for metric in METRICS
                    },
                    **{
                        f"test_overall_{metric}": aggregate_metrics[
                            f"overall_{metric}"
                        ]
                        for metric in METRICS
                    },
                }
            )
            progress.update()

    test_scores = pd.DataFrame(scores)
    print(
        "\nHeld-out test metrics for CV-selected settings "
        f"(classification threshold={CLASSIFICATION_THRESHOLD:.2f}):"
    )
    print(test_scores.to_string(index=False))
    return test_scores


def plot_results(results, summary, best_by_model, test_scores):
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
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    cv_bars = ax.barh(
        best_by_model["model"],
        best_by_model["mean_group_auc"],
        color="steelblue",
    )
    ax.set(
        title="Cross-validation scores for selected settings",
        xlabel="Mean identity-group ROC AUC",
        xlim=(0, 1),
    )
    ax.set_yticks(
        np.arange(len(best_by_model)),
        labels=[
            f"{row.model} ({row.setting})"
            for row in best_by_model.itertuples(index=False)
        ],
    )
    ax.bar_label(cv_bars, fmt="%.3f", padding=3, fontsize=8)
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
    plot_results(results, summary, best_by_model, test_scores)


if __name__ == "__main__":
    main()
