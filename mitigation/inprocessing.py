# mitigation/inprocessing.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Tier 2 — In-processing mitigation.
# Builds fairness directly into the model training loop.
# The model learns to be BOTH accurate AND fair simultaneously.
#
# Technique: Adversarial Debiasing
#   - Two neural networks train against each other
#   - Classifier: predicts the label accurately
#   - Adversary:  tries to guess the protected attribute
#                 from the classifier's predictions
#   - Classifier learns to fool the adversary =
#     its predictions carry no information about the
#     protected attribute
#
# When to use Tier 2:
#   - You can train a model from scratch
#   - Tier 1 (data fix) didn't reduce bias enough
#   - You need the strongest possible fairness guarantee
#   - You have GPU/compute budget (training takes longer)
#
# IMPORTANT: AIF360's AdversarialDebiasing uses TensorFlow 1.x
# session-style API. The compatibility shim below handles this.
# ─────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd

# TensorFlow 1.x compatibility — AIF360 requires this
import tensorflow as tf

# Disable TF2 eager execution so TF1-style sessions work
tf.compat.v1.disable_eager_execution()

# AIF360 in-processing algorithm
from aif360.algorithms.inprocessing import AdversarialDebiasing
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric


# ── HELPER: DataFrame → AIF360 Dataset ────────────────────────
def df_to_aif360(
        df: pd.DataFrame,
        label_col: str,
        protected_attr: str,
        favorable_label: int = 1,
) -> BinaryLabelDataset:
    """Converts a pandas DataFrame into AIF360's BinaryLabelDataset."""
    return BinaryLabelDataset(
        df=df,
        label_names=[label_col],
        protected_attribute_names=[protected_attr],
        favorable_label=favorable_label,
        unfavorable_label=1 - favorable_label,
    )


# ── ADVERSARIAL DEBIASING ──────────────────────────────────────
def apply_adversarial_debiasing(
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        label_col: str,
        protected_attr: str,
        privileged_value: int = 1,
        favorable_label: int = 1,
        num_epochs: int = 50,  # training epochs — increase for better accuracy
        batch_size: int = 128,  # samples per gradient step
        debias: bool = True,  # set False to train WITHOUT fairness constraint
        # (useful to measure accuracy vs fairness tradeoff)
) -> tuple[BinaryLabelDataset, dict]:
    """
    Trains an adversarial debiasing model and returns predictions
    on the test set along with before/after fairness metrics.

    HOW ADVERSARIAL DEBIASING WORKS (step by step):
    ─────────────────────────────────────────────────
    Forward pass (Classifier):
        Input features → hidden layers → P(Y=1 | X)
        Loss_C = cross-entropy(true_label, predicted_label)

    Forward pass (Adversary):
        P(Y=1 | X) → hidden layer → P(A=1 | predicted_Y)
        Loss_A = cross-entropy(true_protected_attr, predicted_attr)

    Backward pass:
        Classifier minimises: Loss_C - λ * Loss_A
            (be accurate, but also confuse the adversary)
        Adversary minimises: Loss_A
            (get better at detecting protected attr)

    λ (adversary_loss_weight) controls the fairness–accuracy tradeoff:
        λ = 0:   no debiasing (standard classifier)
        λ = 0.1: gentle fairness constraint
        λ = 1.0: strong fairness, more accuracy loss

    Args:
        train_df:        training DataFrame (numeric, no NaNs)
        test_df:         test DataFrame (same schema as train_df)
        label_col:       outcome column name
        protected_attr:  protected attribute column name
        privileged_value: value that is historically advantaged
        favorable_label: value of label_col that is the good outcome
        num_epochs:      training epochs (50 is good for demo)
        batch_size:      gradient step batch size
        debias:          whether to apply the adversarial fairness constraint

    Returns:
        predictions:     AIF360 dataset with predicted labels on test_df
        metrics:         dict with accuracy and fairness metrics before/after
    """

    privileged_groups = [{protected_attr: privileged_value}]
    unprivileged_groups = [{protected_attr: 1 - privileged_value}]

    # Convert DataFrames to AIF360 datasets
    train_dataset = df_to_aif360(train_df, label_col, protected_attr, favorable_label)
    test_dataset = df_to_aif360(test_df, label_col, protected_attr, favorable_label)

    # ── MEASURE BEFORE ─────────────────────────────────────────
    # Baseline disparate impact on the test set (before any model)
    metric_dataset = BinaryLabelDatasetMetric(
        test_dataset,
        privileged_groups=privileged_groups,
        unprivileged_groups=unprivileged_groups,
    )
    di_before = metric_dataset.disparate_impact()
    dp_before = metric_dataset.mean_difference()

    # ── CREATE TF SESSION ──────────────────────────────────────
    # AIF360's AdversarialDebiasing uses TF1-style sessions.
    # We create a fresh session for each training run so weights
    # don't carry over between experiments.
    sess = tf.compat.v1.Session()

    # ── BUILD THE MODEL ────────────────────────────────────────
    model = AdversarialDebiasing(
        privileged_groups=privileged_groups,
        unprivileged_groups=unprivileged_groups,

        # scope_name is a TF1 variable namespace — must be unique
        # if you train multiple models in the same process
        scope_name="fairguard_adversarial",

        # debias=True  → trains with adversarial fairness constraint
        # debias=False → trains as a standard classifier (for comparison)
        debias=debias,

        sess=sess,

        # Controls the strength of the fairness constraint
        # Higher = fairer but less accurate
        # 0.1 is a good starting point
        adversary_loss_weight=0.1,

        num_epochs=num_epochs,
        batch_size=batch_size,

        # Suppress TF training output — set to True for debugging
        classifier_num_hidden_units=200,  # neurons in classifier hidden layer
    )

    print(f"[AdversarialDebiasing] Training for {num_epochs} epochs "
          f"(debias={debias})...")

    # ── TRAIN ──────────────────────────────────────────────────
    # fit() runs the adversarial training loop
    model.fit(train_dataset)

    # ── PREDICT ────────────────────────────────────────────────
    # predict() returns an AIF360 dataset with the predicted labels
    # in the .labels field (not a simple array)
    predictions = model.predict(test_dataset)

    # ── MEASURE AFTER ──────────────────────────────────────────
    # ClassificationMetric compares predicted labels to true labels
    metric_after = ClassificationMetric(
        test_dataset,  # ground truth
        predictions,  # model predictions
        privileged_groups=privileged_groups,
        unprivileged_groups=unprivileged_groups,
    )

    # Equal opportunity difference: difference in true positive rates
    # Ideal = 0. Negative = unprivileged group has lower TPR.
    eod_after = metric_after.equal_opportunity_difference()

    # Per-group accuracy
    acc_privileged = metric_after.accuracy(privileged=True)
    acc_unprivileged = metric_after.accuracy(privileged=False)
    acc_overall = metric_after.accuracy()

    # Disparate impact on predictions
    di_after = metric_after.disparate_impact()

    # ── CLOSE SESSION ──────────────────────────────────────────
    # Always close the TF session to free GPU/CPU memory
    sess.close()

    metrics = {
        "technique": "adversarial_debiasing",
        "debias_enabled": debias,
        "num_epochs": num_epochs,
        "disparate_impact_before": round(float(di_before), 4),
        "disparate_impact_after": round(float(di_after), 4),
        "demographic_parity_before": round(float(dp_before), 4),
        "equal_opportunity_difference": round(float(eod_after), 4),
        "accuracy_overall": round(float(acc_overall), 4),
        "accuracy_privileged": round(float(acc_privileged), 4),
        "accuracy_unprivileged": round(float(acc_unprivileged), 4),
    }

    print(f"[AdversarialDebiasing] DI: {di_before:.4f} → {di_after:.4f} | "
          f"Overall accuracy: {acc_overall:.4f}")

    return predictions, metrics


# ── QUICK TEST ─────────────────────────────────────────────────
if __name__ == "__main__":
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(42)
    n = 500

    df = pd.DataFrame({
        "race": rng.integers(0, 2, n).astype(float),
        "credit_score": rng.integers(400, 800, n).astype(float),
        "income": rng.integers(20000, 100000, n).astype(float),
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

    print("=== Testing Adversarial Debiasing ===")
    preds, metrics = apply_adversarial_debiasing(
        train_df, test_df,
        label_col="loan_approved",
        protected_attr="race",
        num_epochs=30,  # reduce for faster testing
    )
    print(metrics)