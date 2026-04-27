# mitigation/router.py
# ─────────────────────────────────────────────────────────────
# PURPOSE: Decides which mitigation tier to apply based on
# the bias metrics and what the user has uploaded.
#
# Two-stage decision:
#   Stage 1 — Rule-based: fast heuristics from the numbers
#   Stage 2 — RAG-guided: Gemini explains WHY and refines choice
#
# The router is called by audit_pipeline.py after bias metrics
# are computed, and before the mitigation function runs.
# ─────────────────────────────────────────────────────────────

import numpy as np
import pandas as pd
from typing import Optional

from mitigation.preprocessing import apply_reweighing, apply_disparate_impact_remover
from mitigation.inprocessing import apply_adversarial_debiasing
from mitigation.postprocessing import apply_equalized_odds, apply_calibrated_equalized_odds

# ── THRESHOLDS ─────────────────────────────────────────────────
# These are the decision boundaries used by the rule-based router.
# Adjust them if your domain has different regulatory standards.

DI_SEVERE = 0.6  # disparate impact below this → very severe bias
DI_MODERATE = 0.8  # below this → moderate bias (US "80% rule" threshold)
DI_OK = 0.9  # below this → mild bias, worth monitoring

DP_SEVERE = -0.20  # demographic parity difference below this → severe


# ── STAGE 1: RULE-BASED ROUTER ─────────────────────────────────
def select_tier_by_rules(
        bias_metrics: dict,
        model_provided: bool,  # True if user uploaded a trained model
        has_proba: bool,  # True if the model outputs probability scores
) -> tuple[str, str]:
    """
    Fast rule-based tier selection. Runs instantly (no API call).

    Decision logic:
    ┌─────────────────────────────────────────────────────────┐
    │ No model uploaded?                                      │
    │   → Tier 1 (pre-processing): only the data is available │
    │                                                         │
    │ Model uploaded + severe bias (DI < 0.6)?                │
    │   → Tier 2 (in-processing): deep fix at training time   │
    │                                                         │
    │ Model uploaded + moderate bias (0.6 ≤ DI < 0.8)?        │
    │   → Tier 3 (post-processing): threshold adjustment      │
    │                                                         │
    │ Model uploaded + mild bias (DI ≥ 0.8)?                  │
    │   → Tier 3 (post-processing): minimal intervention      │
    └─────────────────────────────────────────────────────────┘

    Returns:
        tier:   "preprocessing" | "inprocessing" | "postprocessing"
        reason: human-readable explanation of the decision
    """

    di = bias_metrics.get("disparate_impact", 1.0)
    dp = bias_metrics.get("demographic_parity_difference", 0.0)

    # Case 1: No model uploaded — can only work with data
    if not model_provided:
        return (
            "preprocessing",
            f"No model was uploaded. Tier 1 (pre-processing) is applied directly "
            f"to the training data. Disparate impact is {di:.3f}. "
            f"Reweighing will adjust sample weights to balance group representation."
        )

    # Case 2: Model exists + severe bias
    if di < DI_SEVERE or dp < DP_SEVERE:
        return (
            "inprocessing",
            f"Severe bias detected (DI={di:.3f}, below the {DI_SEVERE} threshold). "
            f"Threshold adjustment (Tier 3) is unlikely to be sufficient. "
            f"Tier 2 adversarial debiasing rebuilds the model with fairness as a "
            f"training objective."
        )

    # Case 3: Model exists + moderate bias
    if di < DI_MODERATE:
        return (
            "postprocessing",
            f"Moderate bias detected (DI={di:.3f}, below the 80% rule threshold of "
            f"{DI_MODERATE}). A model is available. Tier 3 equalized odds "
            f"post-processing adjusts decision thresholds without retraining, "
            f"which is the least disruptive intervention."
        )

    # Case 4: Model exists + mild bias
    return (
        "postprocessing",
        f"Mild bias detected (DI={di:.3f}). Tier 3 calibrated equalized odds "
        f"is recommended to preserve probability calibration while reducing "
        f"the small disparity."
    )


# ── STAGE 2: RAG-GUIDED REFINEMENT ────────────────────────────
def refine_tier_with_rag(
        tier: str,
        reason: str,
        bias_metrics: dict,
        domain: str = "automated decision making",
) -> str:
    """
    Optional second stage: asks the RAG agent to explain the
    tier selection in domain-specific terms with regulatory context.

    This output goes into the audit report alongside the tier choice
    so compliance officers understand WHY a specific fix was chosen.

    Returns:
        A narrative explanation string with regulatory citations.
    """
    # Import here to avoid circular imports at module load time
    from rag_agent import get_audit_chain

    chain = get_audit_chain(bias_metrics)

    question = (
        f"We selected {tier} mitigation because: {reason}. "
        f"This is for a {domain} system. "
        f"Please explain why this tier is appropriate given the bias metrics, "
        f"cite any relevant regulatory guidance, and describe what outcome "
        f"the organisation should expect after applying it."
    )

    explanation = chain.invoke(question)
    return explanation


# ── MAIN ROUTER: RUN THE RIGHT TIER ───────────────────────────
def run_mitigation(
        bias_metrics: dict,
        train_df: Optional[pd.DataFrame] = None,  # required for Tier 1 + 2
        test_df: Optional[pd.DataFrame] = None,  # required for Tier 2
        y_pred: Optional[np.ndarray] = None,  # required for Tier 3
        y_prob: Optional[np.ndarray] = None,  # optional — enables calibrated EqOdds
        label_col: str = "label",
        protected_attr: str = "protected",
        privileged_value: int = 1,
        favorable_label: int = 1,
        use_rag_explanation: bool = True,
) -> dict:
    """
    Top-level mitigation function called by audit_pipeline.py.

    Automatically selects the right tier based on what data and
    model artifacts the user provided, then runs it.

    Args:
        bias_metrics:         dict from compute_bias_metrics()
        train_df:             training DataFrame (Tier 1 + 2)
        test_df:              test DataFrame (Tier 2 + 3)
        y_pred:               model predictions array (Tier 3)
        y_prob:               model probability scores (Tier 3, optional)
        label_col:            outcome column name
        protected_attr:       protected attribute column name
        privileged_value:     privileged group value
        favorable_label:      favorable outcome value
        use_rag_explanation:  whether to call Gemini for the explanation

    Returns:
        result dict with keys:
            tier:          which tier was applied
            reason:        rule-based decision reason
            explanation:   RAG-generated explanation (if enabled)
            metrics:       before/after fairness metrics
            output:        the mitigation output (transformed data or predictions)
    """

    model_provided = (y_pred is not None) or (test_df is not None and train_df is not None)
    has_proba = (y_prob is not None)

    # ── Stage 1: decide which tier ─────────────────────────────
    tier, reason = select_tier_by_rules(bias_metrics, model_provided, has_proba)
    print(f"\n[Router] Selected tier: {tier}")
    print(f"[Router] Reason: {reason}")

    # ── Stage 2: RAG explanation (optional) ────────────────────
    explanation = None
    if use_rag_explanation:
        print("[Router] Generating RAG explanation...")
        try:
            explanation = refine_tier_with_rag(
                tier, reason, bias_metrics,
                domain=bias_metrics.get("domain", "automated decision making"),
            )
        except Exception as e:
            print(f"[Router] RAG explanation failed (non-critical): {e}")
            explanation = reason  # fall back to rule-based reason

    # ── Stage 3: apply the selected tier ───────────────────────
    output = None
    metrics = {}

    if tier == "preprocessing":
        if train_df is None:
            raise ValueError("train_df is required for pre-processing mitigation.")

        print("[Router] Applying Tier 1: Reweighing...")
        output, weights, metrics = apply_reweighing(
            df=train_df,
            label_col=label_col,
            protected_attr=protected_attr,
            privileged_value=privileged_value,
            favorable_label=favorable_label,
        )
        # Attach weights to the result — caller needs these for model.fit()
        metrics["instance_weights"] = weights.tolist()

    elif tier == "inprocessing":
        if train_df is None or test_df is None:
            raise ValueError("train_df and test_df are required for in-processing mitigation.")

        print("[Router] Applying Tier 2: Adversarial Debiasing...")
        output, metrics = apply_adversarial_debiasing(
            train_df=train_df,
            test_df=test_df,
            label_col=label_col,
            protected_attr=protected_attr,
            privileged_value=privileged_value,
            favorable_label=favorable_label,
        )

    elif tier == "postprocessing":
        if test_df is None or y_pred is None:
            raise ValueError("test_df and y_pred are required for post-processing mitigation.")

        if has_proba:
            # Use calibrated version when probability scores are available
            print("[Router] Applying Tier 3: Calibrated Equalized Odds...")
            output, metrics = apply_calibrated_equalized_odds(
                df_true=test_df,
                y_pred=y_pred,
                y_prob=y_prob,
                label_col=label_col,
                protected_attr=protected_attr,
                privileged_value=privileged_value,
                favorable_label=favorable_label,
                cost_constraint="fpr",  # reduce false positives for unprivileged group
            )
        else:
            # Standard equalized odds when only hard predictions are available
            print("[Router] Applying Tier 3: Equalized Odds Post-processing...")
            output, metrics = apply_equalized_odds(
                df_true=test_df,
                y_pred=y_pred,
                label_col=label_col,
                protected_attr=protected_attr,
                privileged_value=privileged_value,
                favorable_label=favorable_label,
            )

    return {
        "tier": tier,
        "reason": reason,
        "explanation": explanation,
        "metrics": metrics,
        "output": output,
    }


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
    df.loc[df["race"] == 1, "loan_approved"] = (
            rng.random(int(df["race"].sum())) < 0.7
    ).astype(float)
    df.loc[df["race"] == 0, "loan_approved"] = (
            rng.random(int((df["race"] == 0).sum())) < 0.4
    ).astype(float)

    train_df, test_df = train_test_split(df, test_size=0.3, random_state=42)

    clf = LogisticRegression()
    clf.fit(train_df[["race", "credit_score"]].values, train_df["loan_approved"].values)
    y_pred = clf.predict(test_df[["race", "credit_score"]].values)
    y_prob = clf.predict_proba(test_df[["race", "credit_score"]].values)[:, 1]

    # Moderate bias scenario → should pick postprocessing
    moderate_metrics = {
        "disparate_impact": 0.73,
        "demographic_parity_difference": -0.15,
        "protected_attribute": "race",
        "domain": "credit lending",
    }

    result = run_mitigation(
        bias_metrics=moderate_metrics,
        test_df=test_df,
        y_pred=y_pred,
        y_prob=y_prob,
        label_col="loan_approved",
        protected_attr="race",
        use_rag_explanation=False,  # set True when GOOGLE_API_KEY is set
    )

    print(f"\nTier selected: {result['tier']}")
    print(f"Reason: {result['reason']}")
    print(f"DI improvement: {result['metrics'].get('di_improvement', 'N/A')}")