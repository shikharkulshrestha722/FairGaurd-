# mitigation/preprocessing.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Tier 1 — Pre-processing mitigation.
# Fixes bias IN THE DATA before any model is trained.
# No model needed. Works on the raw dataset directly.
#
# Two techniques:
#   1. Reweighing          — assigns sample weights to balance groups
#   2. Disparate Impact Remover — repairs feature distributions
#
# When to use Tier 1:
#   - You have the training data and can retrain the model
#   - The bias comes from imbalanced or skewed training data
#   - You want the simplest, most explainable fix
# ─────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd

# AIF360 pre-processing algorithms
from aif360.algorithms.preprocessing import (
    Reweighing,
    DisparateImpactRemover,
)
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric


# ── HELPER: DataFrame → AIF360 Dataset ────────────────────────
def df_to_aif360(
    df: pd.DataFrame,
    label_col: str,
    protected_attr: str,
    favorable_label: int = 1,
) -> BinaryLabelDataset:
    """
    Converts a pandas DataFrame into the BinaryLabelDataset
    format that AIF360 algorithms require.

    AIF360 expects:
    - All columns to be numeric
    - One column as the label (outcome)
    - One or more columns as protected attributes

    Args:
        df:              DataFrame with numeric columns
        label_col:       name of the outcome column
        protected_attr:  name of the protected attribute column
        favorable_label: which label value is the "good" outcome
    """
    dataset = BinaryLabelDataset(
        df=df,
        label_names=[label_col],
        protected_attribute_names=[protected_attr],
        favorable_label=favorable_label,
        unfavorable_label=1 - favorable_label,
    )
    return dataset


# ── HELPER: AIF360 Dataset → DataFrame ────────────────────────
def aif360_to_df(dataset: BinaryLabelDataset) -> pd.DataFrame:
    """
    Converts an AIF360 dataset back to a pandas DataFrame
    so the rest of the pipeline (SHAP, model training) can use it.

    Also extracts the instance_weights array which is needed
    when training a model on the reweighed dataset.
    """
    # convert_to_dataframe() returns (df, metadata_dict)
    df, _ = dataset.convert_to_dataframe()
    return df


# ── TECHNIQUE 1: REWEIGHING ────────────────────────────────────
def apply_reweighing(
    df: pd.DataFrame,
    label_col: str,
    protected_attr: str,
    privileged_value: int = 1,
    favorable_label:  int = 1,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """
    Reweighing assigns a weight to each training sample so that
    the weighted dataset is statistically fair.

    HOW IT WORKS:
    Samples from the unprivileged group that received the
    favorable outcome are UP-weighted (they should have been
    more common). Samples from the privileged group that
    received the favorable outcome are DOWN-weighted.
    The model then trains on weighted samples instead of
    treating all samples equally.

    ANALOGY: Imagine 100 loan applications. 80 White applicants
    were approved, 20 Black applicants were approved. Reweighing
    tells the model "treat each Black approval as if it counts
    4x" — so the model learns from a balanced signal.

    Args:
        df:               training DataFrame (numeric only)
        label_col:        outcome column name
        protected_attr:   protected attribute column name
        privileged_value: value that is historically advantaged
        favorable_label:  value of label_col that is the good outcome

    Returns:
        transformed_df:   DataFrame with same rows, reweighed
        instance_weights: array of per-sample weights (pass to model.fit())
        metrics_before_after: dict with DI before and after
    """

    privileged_groups   = [{protected_attr: privileged_value}]
    unprivileged_groups = [{protected_attr: 1 - privileged_value}]

    # Convert DataFrame → AIF360 dataset
    dataset = df_to_aif360(df, label_col, protected_attr, favorable_label)

    # Measure disparate impact BEFORE reweighing
    metric_before = BinaryLabelDatasetMetric(
        dataset,
        privileged_groups=privileged_groups,
        unprivileged_groups=unprivileged_groups,
    )
    di_before = metric_before.disparate_impact()

    # Fit the reweighing algorithm
    # fit() computes the weight for each (group, label) combination
    rw = Reweighing(
        unprivileged_groups=unprivileged_groups,
        privileged_groups=privileged_groups,
    )
    rw.fit(dataset)

    # transform() applies the computed weights to each sample
    dataset_transformed = rw.transform(dataset)

    # Measure disparate impact AFTER reweighing
    metric_after = BinaryLabelDatasetMetric(
        dataset_transformed,
        privileged_groups=privileged_groups,
        unprivileged_groups=unprivileged_groups,
    )
    di_after = metric_after.disparate_impact()

    # Extract the per-sample weights (shape: [n_samples,])
    # Pass these to sklearn's model.fit(X, y, sample_weight=weights)
    instance_weights = dataset_transformed.instance_weights

    transformed_df = aif360_to_df(dataset_transformed)

    metrics = {
        "technique":       "reweighing",
        "disparate_impact_before": round(float(di_before), 4),
        "disparate_impact_after":  round(float(di_after),  4),
        "improvement":     round(float(di_after - di_before), 4),
    }

    print(f"[Reweighing] DI before: {di_before:.4f} → after: {di_after:.4f}")

    return transformed_df, instance_weights, metrics


# ── TECHNIQUE 2: DISPARATE IMPACT REMOVER ─────────────────────
def apply_disparate_impact_remover(
    df: pd.DataFrame,
    label_col: str,
    protected_attr: str,
    repair_level: float = 0.8,
    favorable_label: int = 1,
) -> tuple[pd.DataFrame, dict]:
    """
    Disparate Impact Remover edits feature values to make the
    feature distributions more similar across groups,
    without changing the labels.

    HOW IT WORKS:
    For each non-protected feature (e.g. "credit score"),
    it shifts the distribution of the unprivileged group
    closer to the overall distribution. A credit score of 580
    for a Black applicant might be repaired to 620 if 620 is
    where that score would fall in the overall distribution.

    repair_level controls the tradeoff:
        0.0 = no repair (original data unchanged)
        1.0 = full repair (distributions completely equalised)
        0.8 = recommended — significant fairness gain,
              modest accuracy loss

    Args:
        df:            training DataFrame
        label_col:     outcome column name
        protected_attr: protected attribute column name
        repair_level:  float in [0.0, 1.0]
        favorable_label: good outcome value

    Returns:
        repaired_df:   DataFrame with repaired feature values
        metrics:       dict with before/after disparate impact
    """

    privileged_groups   = [{protected_attr: 1}]
    unprivileged_groups = [{protected_attr: 0}]

    dataset = df_to_aif360(df, label_col, protected_attr, favorable_label)

    # Measure before
    metric_before = BinaryLabelDatasetMetric(
        dataset,
        privileged_groups=privileged_groups,
        unprivileged_groups=unprivileged_groups,
    )
    di_before = metric_before.disparate_impact()

    # DisparateImpactRemover takes the protected attribute name
    # and the repair level
    dir_algo = DisparateImpactRemover(
        repair_level=repair_level,
        sensitive_attribute=protected_attr,
    )

    # fit_transform() does both in one step for this algorithm
    dataset_repaired = dir_algo.fit_transform(dataset)

    # Measure after
    metric_after = BinaryLabelDatasetMetric(
        dataset_repaired,
        privileged_groups=privileged_groups,
        unprivileged_groups=unprivileged_groups,
    )
    di_after = metric_after.disparate_impact()

    repaired_df = aif360_to_df(dataset_repaired)

    metrics = {
        "technique":               "disparate_impact_remover",
        "repair_level":            repair_level,
        "disparate_impact_before": round(float(di_before), 4),
        "disparate_impact_after":  round(float(di_after),  4),
        "improvement":             round(float(di_after - di_before), 4),
    }

    print(f"[DI Remover] repair_level={repair_level} | "
          f"DI before: {di_before:.4f} → after: {di_after:.4f}")

    return repaired_df, metrics


# ── QUICK TEST ─────────────────────────────────────────────────
if __name__ == "__main__":
    import pandas as pd

    # Synthetic dataset: 200 samples, binary race + outcome
    rng = np.random.default_rng(42)
    n   = 200

    df = pd.DataFrame({
        "race":           rng.integers(0, 2, n),          # 0 or 1
        "credit_score":   rng.integers(400, 800, n),
        "loan_approved":  rng.integers(0, 2, n),
    })

    # Introduce artificial bias: privileged group approved 70% vs 40%
    df.loc[df["race"] == 1, "loan_approved"] = (
        rng.random(df["race"].sum()) < 0.7
    ).astype(int)
    df.loc[df["race"] == 0, "loan_approved"] = (
        rng.random((df["race"] == 0).sum()) < 0.4
    ).astype(int)

    print("=== Testing Reweighing ===")
    rw_df, weights, rw_metrics = apply_reweighing(
        df, "loan_approved", "race"
    )
    print(rw_metrics)

    print("\n=== Testing Disparate Impact Remover ===")
    rep_df, dir_metrics = apply_disparate_impact_remover(
        df, "loan_approved", "race", repair_level=0.8
    )
    print(dir_metrics)