from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_DIR / ".matplotlib-cache"))

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from build_features import (
    CALENDAR_FEATURES,
    OWN_FEATURES,
    SPATIAL_FEATURES,
    SPATIAL_MODEL_FEATURES,
    TARGET_ONLY_FEATURES,
)
from plot_utils import save_figure


HORIZONS = (1, 3, 6, 12, 24)
HIGH_RISK_THRESHOLD = 7
CATEGORICAL_FEATURES = ["station", "station_type"]
FEATURE_SETS = {
    "target_only": TARGET_ONLY_FEATURES,
    "spatial": SPATIAL_MODEL_FEATURES,
}


def load_features() -> pd.DataFrame:
    columns = list(
        dict.fromkeys(
            [
                "timestamp",
                "station",
                "station_type",
                "aqhi",
                *TARGET_ONLY_FEATURES,
                *SPATIAL_FEATURES,
                *(f"target_{horizon}" for horizon in HORIZONS),
            ]
        )
    )
    return pd.read_csv(
        PROJECT_DIR / "data" / "features" / "all_features.csv.gz",
        usecols=columns,
        parse_dates=["timestamp"],
    )


def chronological_splits(
    panel: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return (
        panel[panel["timestamp"].between("2021-01-01", "2023-12-31 23:59:59")],
        panel[panel["timestamp"].between("2024-01-01", "2024-12-31 23:59:59")],
        panel[panel["timestamp"].between("2025-01-01", "2026-06-30 23:59:59")],
    )


def add_simple_baselines(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.sort_values(["station", "timestamp"]).copy()
    group = panel.groupby("station", sort=False)["aqhi"]
    for horizon in HORIZONS:
        panel[f"persistence_{horizon}"] = panel["aqhi"]
        seasonal_lag = 24 - horizon
        panel[f"seasonal_naive_{horizon}"] = group.shift(seasonal_lag)
    return panel


def historical_mean_predictions(
    train: pd.DataFrame,
    target: pd.DataFrame,
    horizon: int,
) -> pd.Series:
    train_target_time = train["timestamp"] + pd.Timedelta(hours=horizon)
    train_calendar = pd.DataFrame(
        {
            "station": train["station"],
            "target": train[f"target_{horizon}"],
            "target_month": train_target_time.dt.month,
            "target_hour": train_target_time.dt.hour,
        }
    ).dropna(subset=["target"])
    calendar_mean = train_calendar.groupby(
        ["station", "target_month", "target_hour"],
        as_index=False,
    )["target"].mean()
    station_mean = train_calendar.groupby("station", as_index=False)["target"].mean().rename(
        columns={"target": "station_mean"}
    )

    target_time = target["timestamp"] + pd.Timedelta(hours=horizon)
    lookup = pd.DataFrame(
        {
            "station": target["station"],
            "target_month": target_time.dt.month,
            "target_hour": target_time.dt.hour,
        }
    )
    lookup = lookup.merge(
        calendar_mean.rename(columns={"target": "calendar_mean"}),
        on=["station", "target_month", "target_hour"],
        how="left",
    ).merge(station_mean, on="station", how="left")
    prediction = lookup["calendar_mean"].fillna(lookup["station_mean"])
    prediction.index = target.index
    return prediction


def regression_metrics(target: pd.Series, prediction: pd.Series) -> dict[str, float]:
    valid = target.notna() & prediction.notna()
    truth = target.loc[valid]
    pred = prediction.loc[valid]
    return {
        "observations": int(valid.sum()),
        "mae": float(mean_absolute_error(truth, pred)),
        "rmse": float(np.sqrt(mean_squared_error(truth, pred))),
    }


def classification_metrics(
    target: pd.Series,
    probability: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    label = target.ge(HIGH_RISK_THRESHOLD).astype(int)
    predicted = (probability >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        label,
        predicted,
        average="binary",
        zero_division=0,
    )
    tn, fp, fn, tp = confusion_matrix(label, predicted, labels=[0, 1]).ravel()
    return {
        "observations": int(len(label)),
        "positive_rate": float(label.mean()),
        "auroc": float(roc_auc_score(label, probability)),
        "auprc": float(average_precision_score(label, probability)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "threshold": float(threshold),
    }


def best_f1_threshold(target: pd.Series, probability: np.ndarray) -> float:
    label = target.ge(HIGH_RISK_THRESHOLD).astype(int)
    precision, recall, thresholds = precision_recall_curve(label, probability)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    if not len(thresholds):
        return 0.5
    best_index = int(np.nanargmax(f1[: len(thresholds)]))
    return float(thresholds[best_index])


def make_preprocessor(numeric_features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        sparse_threshold=0,
    )


def make_ridge(numeric_features: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(numeric_features)),
            ("model", Ridge(alpha=1.0)),
        ]
    )


def make_gradient_boosting(numeric_features: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(numeric_features)),
            (
                "model",
                HistGradientBoostingRegressor(
                    learning_rate=0.08,
                    max_iter=180,
                    max_leaf_nodes=31,
                    min_samples_leaf=40,
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=15,
                    random_state=42,
                ),
            ),
        ]
    )


def make_logistic(numeric_features: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(numeric_features)),
            (
                "model",
                LogisticRegression(
                    max_iter=500,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )


def make_gradient_boosting_classifier(numeric_features: list[str]) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(numeric_features)),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.08,
                    max_iter=180,
                    max_leaf_nodes=31,
                    min_samples_leaf=40,
                    class_weight="balanced",
                    l2_regularization=1.0,
                    early_stopping=True,
                    validation_fraction=0.1,
                    n_iter_no_change=15,
                    random_state=42,
                ),
            ),
        ]
    )


def save_regression_figures(
    baseline_test: pd.DataFrame,
    selected_test: pd.DataFrame,
    validation_metrics: pd.DataFrame,
    figure_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True)
    for axis, metric in zip(axes, ("mae", "rmse")):
        axis.plot(
            baseline_test["horizon_hours"],
            baseline_test[metric],
            marker="o",
            color="#777777",
            label="Persistence",
        )
        axis.plot(
            selected_test["horizon_hours"],
            selected_test[metric],
            marker="o",
            color="#1f6f8b",
            label="Selected model",
        )
        axis.set_xlabel("Forecast horizon (hours)")
        axis.set_ylabel(metric.upper())
        axis.set_xticks(HORIZONS)
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
        axis.set_axisbelow(True)
    axes[0].set_title("Mean absolute error", fontsize=14, fontweight="bold")
    axes[1].set_title("Root mean squared error", fontsize=14, fontweight="bold")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, figure_dir / "model_error_by_horizon.png")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 5))
    for model_name, color in (
        ("Ridge", "#1f6f8b"),
        ("HistGradientBoosting", "#d97706"),
    ):
        for feature_set_name, line_style in (
            ("target_only", "--"),
            ("spatial", "-"),
        ):
            subset = validation_metrics[
                (validation_metrics["model"] == model_name)
                & (validation_metrics["feature_set"] == feature_set_name)
            ].sort_values("horizon_hours")
            axis.plot(
                subset["horizon_hours"],
                subset["mae"],
                marker="o",
                linewidth=2,
                linestyle=line_style,
                color=color,
                label=f"{'HGB' if model_name == 'HistGradientBoosting' else model_name} / {'spatial' if feature_set_name == 'spatial' else 'target only'}",
            )
    axis.set_xticks(HORIZONS)
    axis.set_xlabel("Forecast horizon (hours)")
    axis.set_ylabel("Validation MAE")
    axis.set_title("Model and feature-set comparison", fontsize=14, fontweight="bold")
    axis.legend(frameon=False, ncol=2)
    axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axis.set_axisbelow(True)
    fig.tight_layout()
    save_figure(fig, figure_dir / "model_feature_comparison.png")
    plt.close(fig)


def run_regression(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    validation_rows = []
    baseline_validation_rows = []
    baseline_test_rows = []
    fitted_models = {}

    for horizon in HORIZONS:
        target_column = f"target_{horizon}"
        train_h = train.dropna(subset=[target_column]).copy()
        validation_h = validation.dropna(subset=[target_column]).copy()
        test_h = test.dropna(subset=[target_column]).copy()

        print(f"Training regression models for {horizon}h horizon", flush=True)
        for feature_set_name, numeric_features in FEATURE_SETS.items():
            feature_columns = numeric_features + CATEGORICAL_FEATURES
            for model_name, model in (
                ("Ridge", make_ridge(numeric_features)),
                ("HistGradientBoosting", make_gradient_boosting(numeric_features)),
            ):
                started = time.time()
                model.fit(train_h[feature_columns], train_h[target_column])
                elapsed = time.time() - started
                prediction = model.predict(validation_h[feature_columns])
                metrics = regression_metrics(validation_h[target_column], pd.Series(prediction, index=validation_h.index))
                validation_rows.append(
                    {
                        "horizon_hours": horizon,
                        "model": model_name,
                        "feature_set": feature_set_name,
                        "fit_seconds": elapsed,
                        **metrics,
                    }
                )
                fitted_models[(horizon, model_name, feature_set_name)] = model
                print(
                    f"  {model_name}/{feature_set_name}: validation MAE={metrics['mae']:.4f}",
                    flush=True,
                )

        for baseline_name, prediction in (
            ("Persistence", validation_h[f"persistence_{horizon}"]),
            ("SeasonalNaive", validation_h[f"seasonal_naive_{horizon}"]),
            (
                "HistoricalMean",
                historical_mean_predictions(train_h, validation_h, horizon),
            ),
        ):
            baseline_validation_rows.append(
                {
                    "horizon_hours": horizon,
                    "baseline": baseline_name,
                    **regression_metrics(validation_h[target_column], prediction),
                }
            )

        for baseline_name, prediction in (
            ("Persistence", test_h[f"persistence_{horizon}"]),
            ("SeasonalNaive", test_h[f"seasonal_naive_{horizon}"]),
            (
                "HistoricalMean",
                historical_mean_predictions(train_h, test_h, horizon),
            ),
        ):
            baseline_test_rows.append(
                {
                    "horizon_hours": horizon,
                    "baseline": baseline_name,
                    **regression_metrics(test_h[target_column], prediction),
                }
            )

    validation_metrics = pd.DataFrame(validation_rows)
    baseline_validation = pd.DataFrame(baseline_validation_rows)
    selection_rows = []
    for horizon in HORIZONS:
        best_model = (
            validation_metrics[validation_metrics["horizon_hours"] == horizon]
            .sort_values("mae")
            .iloc[0]
        )
        best_baseline = (
            baseline_validation[baseline_validation["horizon_hours"] == horizon]
            .sort_values("mae")
            .iloc[0]
        )
        if best_baseline["mae"] <= best_model["mae"]:
            selection_rows.append(
                {
                    "horizon_hours": horizon,
                    "model": best_baseline["baseline"],
                    "feature_set": "baseline",
                    "fit_seconds": 0.0,
                    "observations": best_baseline["observations"],
                    "mae": best_baseline["mae"],
                    "rmse": best_baseline["rmse"],
                    "selection_rule": "Lowest validation MAE including baselines",
                }
            )
        else:
            row = best_model.to_dict()
            row["selection_rule"] = "Lowest validation MAE including baselines"
            selection_rows.append(row)
    selected = pd.DataFrame(selection_rows)

    test_rows = []
    all_test_rows = []
    prediction_frames = []
    for _, row in selected.iterrows():
        horizon = int(row["horizon_hours"])
        model_name = row["model"]
        feature_set_name = row["feature_set"]
        test_h = test.dropna(subset=[f"target_{horizon}"]).copy()
        if feature_set_name == "baseline":
            if model_name == "Persistence":
                prediction = test_h[f"persistence_{horizon}"].to_numpy()
            elif model_name == "SeasonalNaive":
                prediction = test_h[f"seasonal_naive_{horizon}"].to_numpy()
            elif model_name == "HistoricalMean":
                prediction = historical_mean_predictions(train_h, test_h, horizon).to_numpy()
            else:
                raise ValueError(f"Unknown baseline: {model_name}")
        else:
            numeric_features = FEATURE_SETS[feature_set_name]
            feature_columns = numeric_features + CATEGORICAL_FEATURES
            model = fitted_models[(horizon, model_name, feature_set_name)]
            prediction = model.predict(test_h[feature_columns])
        metrics = regression_metrics(test_h[f"target_{horizon}"], pd.Series(prediction, index=test_h.index))
        test_rows.append(
            {
                "horizon_hours": horizon,
                "model": model_name,
                "feature_set": feature_set_name,
                **metrics,
            }
        )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "timestamp": test_h["timestamp"],
                    "station": test_h["station"],
                    "station_type": test_h["station_type"],
                    "horizon_hours": horizon,
                    "actual_aqhi": test_h[f"target_{horizon}"],
                    "predicted_aqhi": prediction,
                }
            )
        )
        if feature_set_name != "baseline":
            models_dir = PROJECT_DIR / "models"
            models_dir.mkdir(exist_ok=True)
            joblib.dump(
                fitted_models[(horizon, model_name, feature_set_name)],
                models_dir / f"regression_{horizon}h_{model_name}_{feature_set_name}.joblib",
            )

    for horizon in HORIZONS:
        test_h = test.dropna(subset=[f"target_{horizon}"]).copy()
        for feature_set_name, numeric_features in FEATURE_SETS.items():
            feature_columns = numeric_features + CATEGORICAL_FEATURES
            for model_name in ("Ridge", "HistGradientBoosting"):
                model = fitted_models[(horizon, model_name, feature_set_name)]
                prediction = model.predict(test_h[feature_columns])
                all_test_rows.append(
                    {
                        "horizon_hours": horizon,
                        "model": model_name,
                        "feature_set": feature_set_name,
                        **regression_metrics(
                            test_h[f"target_{horizon}"],
                            pd.Series(prediction, index=test_h.index),
                        ),
                    }
                )

    test_predictions = pd.concat(prediction_frames, ignore_index=True)
    test_predictions["error"] = test_predictions["actual_aqhi"] - test_predictions["predicted_aqhi"]
    test_predictions["absolute_error"] = test_predictions["error"].abs()
    return (
        validation_metrics,
        pd.DataFrame(baseline_validation_rows),
        pd.DataFrame(test_rows),
        pd.DataFrame(baseline_test_rows),
        selected,
        test_predictions,
        pd.DataFrame(all_test_rows),
    )


def run_classification(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    horizon = 24
    target_column = "target_24"
    train_h = train.dropna(subset=[target_column]).copy()
    validation_h = validation.dropna(subset=[target_column]).copy()
    test_h = test.dropna(subset=[target_column]).copy()
    train_label = train_h[target_column].ge(HIGH_RISK_THRESHOLD).astype(int)
    validation_label = validation_h[target_column].ge(HIGH_RISK_THRESHOLD).astype(int)
    test_label = test_h[target_column].ge(HIGH_RISK_THRESHOLD).astype(int)

    validation_rows = []
    fitted = {}
    for feature_set_name, numeric_features in FEATURE_SETS.items():
        feature_columns = numeric_features + CATEGORICAL_FEATURES
        for model_name, model in (
            ("LogisticRegression", make_logistic(numeric_features)),
            (
                "HistGradientBoostingClassifier",
                make_gradient_boosting_classifier(numeric_features),
            ),
        ):
            print(f"Training classifier {model_name}/{feature_set_name}", flush=True)
            started = time.time()
            model.fit(train_h[feature_columns], train_label)
            probability = model.predict_proba(validation_h[feature_columns])[:, 1]
            threshold = best_f1_threshold(validation_h[target_column], probability)
            metrics = classification_metrics(
                validation_h[target_column],
                probability,
                threshold=threshold,
            )
            validation_rows.append(
                {
                    "model": model_name,
                    "feature_set": feature_set_name,
                    "fit_seconds": time.time() - started,
                    **metrics,
                }
            )
            fitted[(model_name, feature_set_name)] = (model, threshold)

    validation_metrics = pd.DataFrame(validation_rows).sort_values(
        ["auprc", "f1"],
        ascending=False,
    )
    selected = validation_metrics.iloc[0].to_dict()
    selected_model, selected_threshold = fitted[
        (selected["model"], selected["feature_set"])
    ]
    selected_features = FEATURE_SETS[selected["feature_set"]] + CATEGORICAL_FEATURES
    test_probability = selected_model.predict_proba(test_h[selected_features])[:, 1]
    test_metrics = {
        "model": selected["model"],
        "feature_set": selected["feature_set"],
        "selection_rule": "Highest validation AUPRC; F1 used as tie-breaker",
        **classification_metrics(
            test_h[target_column],
            test_probability,
            threshold=selected_threshold,
        ),
    }

    del validation_label
    validation_baseline_probability = (
        validation_h["aqhi"].ge(HIGH_RISK_THRESHOLD).astype(float).to_numpy()
    )
    test_baseline_probability = (
        test_h["aqhi"].ge(HIGH_RISK_THRESHOLD).astype(float).to_numpy()
    )
    baseline_metrics = pd.DataFrame(
        [
            {
                "evaluation_set": "validation",
                "model": "Persistence",
                **classification_metrics(
                    validation_h[target_column],
                    validation_baseline_probability,
                    threshold=0.5,
                ),
            },
            {
                "evaluation_set": "test",
                "model": "Persistence",
                **classification_metrics(
                    test_h[target_column],
                    test_baseline_probability,
                    threshold=0.5,
                ),
            },
        ]
    )

    models_dir = PROJECT_DIR / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump(
        selected_model,
        models_dir
        / f"classifier_24h_{selected['model']}_{selected['feature_set']}.joblib",
    )
    predictions = pd.DataFrame(
        {
            "timestamp": test_h["timestamp"],
            "station": test_h["station"],
            "actual_aqhi": test_h[target_column],
            "high_risk_label": test_label,
            "high_risk_probability": test_probability,
            "predicted_high_risk": (
                test_probability >= selected_threshold
            ).astype(int),
            "selected_threshold": selected_threshold,
        }
    )
    all_test_rows = []
    for feature_set_name, numeric_features in FEATURE_SETS.items():
        feature_columns = numeric_features + CATEGORICAL_FEATURES
        for model_name in ("LogisticRegression", "HistGradientBoostingClassifier"):
            model, threshold = fitted[(model_name, feature_set_name)]
            probability = model.predict_proba(test_h[feature_columns])[:, 1]
            all_test_rows.append(
                {
                    "model": model_name,
                    "feature_set": feature_set_name,
                    **classification_metrics(
                        test_h[target_column],
                        probability,
                        threshold=threshold,
                    ),
                }
            )
    return (
        validation_metrics,
        pd.DataFrame([test_metrics]),
        baseline_metrics,
        predictions,
        pd.DataFrame(all_test_rows),
    )


def save_classification_figure(
    validation_metrics: pd.DataFrame,
    test_metrics: pd.DataFrame,
    baseline_metrics: pd.DataFrame,
    figure_dir: Path,
) -> None:
    fig, axis = plt.subplots(figsize=(9, 5))
    plot_data = validation_metrics.sort_values("auprc")
    labels = [
        (
            ("HGB" if row.model == "HistGradientBoostingClassifier" else "Logistic")
            + " / "
            + ("spatial" if row.feature_set == "spatial" else "target only")
        )
        for row in plot_data.itertuples()
    ]
    bars = axis.barh(
        range(len(plot_data)),
        plot_data["auprc"],
        color=[
            "#1f6f8b" if "spatial" in label else "#d97706"
            for label in labels
        ],
    )
    baseline_validation = baseline_metrics[
        baseline_metrics["evaluation_set"] == "validation"
    ].iloc[0]["auprc"]
    axis.axvline(
        baseline_validation,
        color="#555555",
        linestyle="--",
        linewidth=1.2,
        label=f"Persistence = {baseline_validation:.3f}",
    )
    for bar, value in zip(bars, plot_data["auprc"]):
        axis.text(
            value + 0.0025,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=8.5,
        )
    axis.set_xlim(0, max(0.16, float(plot_data["auprc"].max()) * 1.15))
    axis.set_yticks(range(len(labels)), labels, fontsize=9)
    axis.set_xlabel("Validation AUPRC")
    axis.set_title(
        "24-hour high-risk model selection\nValidation AUPRC",
        fontsize=14,
        fontweight="bold",
    )
    axis.grid(axis="x", color="#dddddd", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    save_figure(fig, figure_dir / "high_risk_model_comparison.png")
    plt.close(fig)

    selected_test = test_metrics.iloc[0]
    baseline_test = baseline_metrics[
        baseline_metrics["evaluation_set"] == "test"
    ].iloc[0]
    metric_names = ["auroc", "auprc", "f1"]
    metric_labels = ["AUROC", "AUPRC", "F1"]
    selected_values = [float(selected_test[name]) for name in metric_names]
    baseline_values = [float(baseline_test[name]) for name in metric_names]

    fig, axis = plt.subplots(figsize=(9, 5))
    y_positions = np.arange(len(metric_labels))
    bar_height = 0.34
    selected_bars = axis.barh(
        y_positions + bar_height / 2,
        selected_values,
        height=bar_height,
        color="#1f6f8b",
        label="HGB spatial (test)",
    )
    baseline_bars = axis.barh(
        y_positions - bar_height / 2,
        baseline_values,
        height=bar_height,
        color="#777777",
        label="Persistence (test)",
    )
    for bar, value in zip(selected_bars, selected_values):
        axis.text(
            value + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=9,
        )
    for bar, value in zip(baseline_bars, baseline_values):
        axis.text(
            value + 0.01,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}",
            va="center",
            fontsize=9,
        )
    axis.set_xlim(0, 1.0)
    axis.set_yticks(y_positions, metric_labels)
    axis.invert_yaxis()
    axis.set_xlabel("Test score")
    axis.set_title(
        "24-hour high-risk classification on test set\nSelected HGB spatial vs persistence",
        fontsize=14,
        fontweight="bold",
    )
    axis.grid(axis="x", color="#dddddd", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    save_figure(fig, figure_dir / "high_risk_test_metrics.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--classification-only",
        action="store_true",
        help="Reuse the completed regression outputs and rerun classification only.",
    )
    args = parser.parse_args()

    table_dir = PROJECT_DIR / "results" / "tables"
    figure_dir = PROJECT_DIR / "results" / "figures"
    prediction_dir = PROJECT_DIR / "results" / "predictions"
    for directory in (table_dir, figure_dir, prediction_dir):
        directory.mkdir(parents=True, exist_ok=True)

    panel = add_simple_baselines(load_features())
    train, validation, test = chronological_splits(panel)

    if not args.classification_only:
        (
            validation_metrics,
            baseline_validation,
            test_metrics,
            baseline_test,
            selected,
            test_predictions,
            all_model_test_metrics,
        ) = run_regression(train, validation, test)
        validation_metrics.to_csv(table_dir / "model_validation_metrics.csv", index=False)
        baseline_validation.to_csv(table_dir / "baseline_validation_metrics.csv", index=False)
        test_metrics.to_csv(table_dir / "model_test_metrics.csv", index=False)
        baseline_test.to_csv(table_dir / "baseline_test_metrics.csv", index=False)
        all_model_test_metrics.to_csv(
            table_dir / "model_test_all_metrics.csv",
            index=False,
        )
        selected.to_csv(table_dir / "selected_regression_models.csv", index=False)
        test_predictions.to_csv(
            prediction_dir / "test_aqhi_predictions.csv.gz",
            index=False,
        )
        test_predictions.groupby(["horizon_hours", "station"], as_index=False).agg(
            observations=("absolute_error", "size"),
            mae=("absolute_error", "mean"),
            rmse=("error", lambda values: float(np.sqrt(np.mean(values**2)))),
        ).to_csv(table_dir / "selected_model_station_metrics.csv", index=False)

    (
        classification_validation,
        classification_test,
        classification_baseline,
        classification_predictions,
        classification_all_test,
    ) = run_classification(train, validation, test)
    classification_validation.to_csv(
        table_dir / "classification_validation_metrics.csv",
        index=False,
    )
    classification_test.to_csv(table_dir / "classification_test_metrics.csv", index=False)
    classification_baseline.to_csv(
        table_dir / "classification_baseline_metrics.csv",
        index=False,
    )
    classification_all_test.to_csv(
        table_dir / "classification_test_all_metrics.csv",
        index=False,
    )
    classification_predictions.to_csv(
        prediction_dir / "test_high_risk_probabilities.csv.gz",
        index=False,
    )

    if not args.classification_only:
        save_regression_figures(
            baseline_test[baseline_test["baseline"] == "Persistence"],
            test_metrics,
            validation_metrics,
            figure_dir,
        )
    save_classification_figure(
        classification_validation,
        classification_test,
        classification_baseline,
        figure_dir,
    )

    if not args.classification_only:
        print("\nSelected regression models:")
        print(selected.to_string(index=False))
        print("\nSelected model test metrics:")
        print(test_metrics.to_string(index=False))
    print("\nClassification test metrics:")
    print(classification_test.to_string(index=False))


if __name__ == "__main__":
    main()

