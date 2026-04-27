# mitigation/postprocessing.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Tier 3 — Post-processing mitigation.
# Adjusts the OUTPUTS of an already-trained model.
# The model itself is never retrained or modified.
#
# Two techniques:
#   1. Equalized Odds Post-processing
#      — adjusts thresholds so FPR and TPR are equal across groups
#   2. Calibrated Equalized Odds
#      — same goal but preserves calibration (probability scores)
#
# When to use Tier 3:
#   - You cannot retrain the model (vendor model, black box)
#   - You need the fastest possible fix (no retraining needed)
#   - You want to compare before/after on the exact same model
#   - Great for the COMPAS demo — apply live during the presentation
# ─────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd

from aif360.algorithms.postprocessing import (
    EqOddsPostprocessing,
    CalibratedEqOddsPostprocessing,
)
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric


# ── HELPER: Build AIF360 dataset with predictions ─────────────
def build_prediction_dataset(
        df_true: pd.DataFrame,  # ground truth labels
        y_pred: np.ndarray,  # model's predicted labels (0 or 1)
        label_col: str,
        protected_attr: str,
        favorable_label: int = 1,
) -> tuple[BinaryLabelDataset, BinaryLabelDataset]:
    """
    AIF360 post-processing algorithms need two datasets:
        dataset_true: ground truth labels (what actually happened)
        dataset_pred: model predictions (what the model said)

    This helper builds both from a DataFrame and a predictions array.

    Args:
        df_true:        DataFrame with true labels
        y_pred:         array of predicted labels from your model
        label_col:      name of the label column in df_true
        protected_attr: name of the protected attribute column
        favorable_label: value of label_col that is the good outcome

    Returns:
        (dataset_true, dataset_pred): both as BinaryLabelDataset
    """

    # Ground truth dataset — uses actual labels from df_true
    dataset_true = BinaryLabelDataset(
        df=df_true,
        label_names=[label_col],
        protected_attribute_names=[protected_attr],
        favorable_label=favorable_label,
        unfavorable_label=1 - favorable_label,
    )

    # Prediction dataset — same structure but labels replaced by y_pred
    df_pred = df_true.copy()
    df_pred[label_col] = y_pred  # overwrite with model predictions

    dataset_pred = BinaryLabelDataset(
        df=df_pred,
        label_names=[label_col],
        protected_attribute_names=[protected_attr],
        favorable_label=favorable_label,
        unfavorable_label=1 - favorable_label,
    )

    return dataset_true, dataset_pred


# ── MEASURE CLASSIFICATION METRICS ────────────────────────────
def measure_classification_metrics(
        dataset_true: BinaryLabelDataset,
        dataset_pred: BinaryLabelDataset,
        privileged_groups: list,
        unprivileged_groups: list,
) -> dict:
    """
    Computes the key fairness + accuracy metrics between ground
    truth and predictions. Used for both before and after comparison.
    """
    metric = ClassificationMetric(
        dataset_true,
        dataset_pred,
        privileged_groups=privileged_groups,
        unprivileged_groups=unprivileged_groups,
    )

    return {
        "disparate_impact": round(float(metric.disparate_impact()), 4),
        "equal_opportunity_difference": round(float(metric.equal_opportunity_difference()), 4),
        "average_odds_difference": round(float(metric.average_odds_difference()), 4),
        "accuracy": round(float(metric.accuracy()), 4),
        "accuracy_privileged": round(float(metric.accuracy(privileged=True)), 4),
        "accuracy_unprivileged": round(float(metric.accuracy(privileged=False)), 4),
        # True positive rate per group
        "tpr_privileged": round(float(metric.true_positive_rate(privileged=True)), 4),
        "tpr_unprivileged": round(float(metric.true_positive_rate(privileged=False)), 4),
        # False positive rate per group
        "fpr_privileged": round(float(metric.false_positive_rate(privileged=True)), 4),
        "fpr_unprivileged": round(float(metric.false_positive_rate(privileged=False)), 4),
    }


# ── TECHNIQUE 1: EQUALIZED ODDS POST-PROCESSING ───────────────
def apply_equalized_odds(
        df_true: pd.DataFrame,
        y_pred: np.ndarray,
        label_col: str,
        protected_attr: str,
        privileged_value: int = 1,
        favorable_label: int = 1,
        seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """
    Adjusts the model's decision thresholds so that:
        TPR (true positive rate) is equal across groups
        FPR (false positive rate) is equal across groups

    HOW IT WORKS:
    The algorithm finds group-specific thresholds. For example:
        Privileged group:   approve if model_score > 0.6
        Unprivileged group: approve if model_score > 0.45

    This is mathematically derived to satisfy equalized odds
    rather than tuned manually. It uses randomisation
    (controlled by seed) for the borderline cases.

    REAL-WORLD EXAMPLE (COMPAS):
    Before: Black defendants have 44.9% FPR vs 23.5% for White
    After:  Both groups have similar FPR (~30%)

    NOTE: This DOES reduce overall accuracy slightly. That is
    the fairness–accuracy tradeoff. The accuracy cost is
    the moral price of treating groups equally.

    Args:
        df_true:         DataFrame with ground truth labels
        y_pred:          model's predicted labels (0 or 1 array)
        label_col:       outcome column name
        protected_attr:  protected attribute column name
        privileged_value: value that is historically advantaged
        favorable_label: value of label_col that is the good outcome
        seed:            random seed for reproducibility

    Returns:
        y_adjusted:      new predicted labels after threshold adjustment
        comparison:      dict with metrics before and after
    """

    privileged_groups = [{protected_attr: privileged_value}]
    unprivileged_groups = [{protected_attr: 1 - privileged_value}]

    # Build both AIF360 datasets
    dataset_true, dataset_pred = build_prediction_dataset(
        df_true, y_pred, label_col, protected_attr, favorable_label
    )

    # Measure BEFORE
    metrics_before = measure_classification_metrics(
        dataset_true, dataset_pred, privileged_groups, unprivileged_groups
    )
    print(f"[EqOdds] BEFORE — DI: {metrics_before['disparate_impact']} | "
          f"EOD: {metrics_before['equal_opportunity_difference']}")

    # Fit the equalized odds post-processor
    # fit() learns the optimal thresholds on the validation set
    # (using dataset_true as validation ground truth)
    eqodds = EqOddsPostprocessing(
        privileged_groups=privileged_groups,
        unprivileged_groups=unprivileged_groups,
        seed=seed,
    )
    eqodds.fit(dataset_true, dataset_pred)

    # predict() applies the learned thresholds to get new labels
    dataset_adjusted = eqodds.predict(dataset_pred)

    # Extract adjusted labels as a numpy array
    # .labels is shape (n_samples, 1) — flatten to 1D
    y_adjusted = dataset_adjusted.labels.flatten()

    # Rebuild a prediction dataset from the adjusted labels
    # so we can measure post-adjustment fairness metrics
    _, dataset_adjusted_wrapped = build_prediction_dataset(
        df_true, y_adjusted, label_col, protected_attr, favorable_label
    )

    # Measure AFTER
    metrics_after = measure_classification_metrics(
        dataset_true, dataset_adjusted_wrapped, privileged_groups, unprivileged_groups
    )
    print(f"[EqOdds] AFTER  — DI: {metrics_after['disparate_impact']} | "
          f"EOD: {metrics_after['equal_opportunity_difference']}")

    comparison = {
        "technique": "equalized_odds_postprocessing",
        "before": metrics_before,
        "after": metrics_after,
        "di_improvement": round(
            metrics_after["disparate_impact"] - metrics_before["disparate_impact"], 4
        ),
        "eod_improvement": round(
            abs(metrics_before["equal_opportunity_difference"])
            - abs(metrics_after["equal_opportunity_difference"]),
            4,
        ),
    }

    return y_adjusted, comparison


# ── TECHNIQUE 2: CALIBRATED EQUALIZED ODDS ────────────────────
def apply_calibrated_equalized_odds(
        df_true: pd.DataFrame,
        y_pred: np.ndarray,
        y_prob: np.ndarray,  # model's probability scores (not just 0/1)
        label_col: str,
        protected_attr: str,
        privileged_value: int = 1,
        favorable_label: int = 1,
        cost_constraint: str = "fpr",  # "fnr", "fpr", or "weighted"
) -> tuple[np.ndarray, dict]:
    """
    Similar to Equalized Odds but uses the model's probability
    scores (soft predictions) rather than hard 0/1 labels.

    This preserves calibration — the property that P(Y=1|score=0.7)
    ≈ 0.7 for all groups. Standard EqOdds can break calibration.

    cost_constraint controls WHICH fairness metric to prioritise:
        "fpr":      equalise false positive rates
                    (use in criminal justice — reduces wrongful
                     high-risk scores for unprivileged group)
        "fnr":      equalise false negative rates
                    (use in healthcare — reduces missed diagnoses
                     for unprivileged group)
        "weighted": minimise weighted sum of FPR + FNR difference

    WHEN TO USE CALIBRATED OVER STANDARD:
    Use this when your model outputs probabilities (most do) AND
    downstream consumers rely on those probabilities for decisions
    (e.g. a loan officer who sees "73% risk" not just "high/low").

    Args:
        df_true:         DataFrame with ground truth labels
        y_pred:          model's predicted labels (0 or 1)
        y_prob:          model's probability scores (float in [0,1])
        label_col:       outcome column name
        protected_attr:  protected attribute column name
        privileged_value: value that is historically advantaged
        favorable_label: value of label_col that is good outcome
        cost_constraint: which rate to equalise ("fpr", "fnr", "weighted")

    Returns:
        y_adjusted:   new predicted labels
        comparison:   dict with metrics before and after
    """

    privileged_groups = [{protected_attr: privileged_value}]
    unprivileged_groups = [{protected_attr: 1 - privileged_value}]

    dataset_true, dataset_pred = build_prediction_dataset(
        df_true, y_pred, label_col, protected_attr, favorable_label
    )

    # Attach probability scores to the prediction dataset
    # AIF360 stores them in .scores (shape: [n_samples, 1])
    dataset_pred.scores = y_prob.reshape(-1, 1)

    # Measure BEFORE
    metrics_before = measure_classification_metrics(
        dataset_true, dataset_pred, privileged_groups, unprivileged_groups
    )
    print(f"[CalibratedEqOdds] BEFORE — DI: {metrics_before['disparate_impact']} | "
          f"EOD: {metrics_before['equal_opportunity_difference']}")

    # Fit calibrated equalized odds
    cal_eqodds = CalibratedEqOddsPostprocessing(
        privileged_groups=privileged_groups,
        unprivileged_groups=unprivileged_groups,
        cost_constraint=cost_constraint,  # "fpr", "fnr", or "weighted"
        seed=42,
    )
    cal_eqodds.fit(dataset_true, dataset_pred)

    # predict() returns dataset with adjusted labels and scores
    dataset_adjusted = cal_eqodds.predict(dataset_pred)
    y_adjusted = dataset_adjusted.labels.flatten()

    _, dataset_adjusted_wrapped = build_prediction_dataset(
        df_true, y_adjusted, label_col, protected_attr, favorable_label
    )

    # Measure AFTER
    metrics_after = measure_classification_metrics(
        dataset_true, dataset_adjusted_wrapped, privileged_groups, unprivileged_groups
    )
    print(f"[CalibratedEqOdds] AFTER  — DI: {metrics_after['disparate_impact']} | "
          f"EOD: {metrics_after['equal_opportunity_difference']}")

    comparison = {
        "technique": "calibrated_equalized_odds",
        "cost_constraint": cost_constraint,
        "before": metrics_before,
        "after": metrics_after,
        "di_improvement": round(
            metrics_after["disparate_impact"] - metrics_before["disparate_impact"], 4
        ),
        "eod_improvement": round(
            abs(metrics_before["equal_opportunity_difference"])
            - abs(metrics_after["equal_opportunity_difference"]),
            4,
        ),
    }

    return y_adjusted, comparison


# ── QUICK TEST ─────────────────────────────────────────────────
if __name__ == "__main__":
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(42)
    n = 400

    df = pd.DataFrame({
        "race": rng.integers(0, 2, n).astype(float),
        "credit_score": rng.integers(400, 800, n).astype(float),
        "loan_approved": rng.integers(0, 2, n).astype(float),
    })

    # Inject bias
    df.loc[df["race"] == 1, "loan_approved"] = (
            rng.random(int(df["race"].sum())) < 0.7
    ).astype(float)
    df.loc[df["race"] == 0, "loan_approved"] = (
            rng.random(int((df["race"] == 0).sum())) < 0.4
    ).astype(float)

    train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)

    # Train a basic logistic regression (biased)
    X_train = train_df[["race", "credit_score"]].values
    y_train = train_df["loan_approved"].values
    X_test = test_df[["race", "credit_score"]].values

    clf = LogisticRegression()
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    print("=== Testing Equalized Odds Post-processing ===")
    y_adj, comparison = apply_equalized_odds(
        test_df, y_pred, "loan_approved", "race"
    )
    print("DI improvement:", comparison["di_improvement"])

    print("\n=== Testing Calibrated Equalized Odds ===")
    y_adj_cal, comparison_cal = apply_calibrated_equalized_odds(
        test_df, y_pred, y_prob, "loan_approved", "race", cost_constraint="fpr"
    )
    print("DI improvement:", comparison_cal["di_improvement"])