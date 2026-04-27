import json

import pandas as pd
from fairlearn.metrics import MetricFrame, selection_rate

from rag_agent import get_audit_chain


def compute_bias_metrics(
    df: pd.DataFrame,
    label_col: str,
    protected_attr: str,
    prediction_col: str | None = None,
    privileged_value: int = 1,
    favorable_label: int = 1,
) -> dict:
    """
    Compute fairness metrics with Fairlearn and accuracy when predictions exist.

    If prediction_col is provided, fairness is measured on model predictions and
    accuracy compares predictions to labels. Otherwise, the observed label column
    is treated as the selected outcome to preserve dataset-level auditing.
    """

    y_true = df[label_col]
    y_pred = df[prediction_col] if prediction_col else y_true
    sensitive = df[protected_attr]

    metric_frame = MetricFrame(
        metrics=selection_rate,
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive,
        sample_params={"pos_label": favorable_label},
    )

    group_rates = metric_frame.by_group
    unprivileged_value = 1 - privileged_value

    if privileged_value not in group_rates.index:
        raise ValueError(
            f"Privileged value {privileged_value!r} not found in '{protected_attr}'."
        )
    if unprivileged_value not in group_rates.index:
        raise ValueError(
            f"Unprivileged value {unprivileged_value!r} not found in '{protected_attr}'."
        )

    privileged_rate = float(group_rates.loc[privileged_value])
    unprivileged_rate = float(group_rates.loc[unprivileged_value])

    demographic_parity_diff = unprivileged_rate - privileged_rate
    disparate_impact = None
    if privileged_rate != 0:
        disparate_impact = round(float(unprivileged_rate / privileged_rate), 4)

    accuracy = None
    correct_predictions = None
    if prediction_col:
        correct_predictions = int((y_true == y_pred).sum())
        accuracy = round(float((y_true == y_pred).mean()), 4)

    metrics = {
        "demographic_parity_difference": round(float(demographic_parity_diff), 4),
        "disparate_impact": disparate_impact,
        "privileged_selection_rate": round(privileged_rate, 4),
        "unprivileged_selection_rate": round(unprivileged_rate, 4),
        "accuracy": accuracy,
        "correct_predictions": correct_predictions,
        "prediction_column": prediction_col,
        "fairness_basis": "predictions" if prediction_col else "observed_labels",
        "protected_attribute": protected_attr,
        "label_column": label_col,
        "privileged_value": privileged_value,
        "favorable_label": favorable_label,
        "total_samples": len(df),
    }

    print("[Bias Engine] Metrics computed:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    return metrics


def generate_audit_report(bias_metrics: dict) -> dict:
    chain = get_audit_chain(bias_metrics)

    combined_question = f"""
Return a JSON object with exactly these keys:
- what_it_means
- regulatory
- remediation

For what_it_means:
Explain what a disparate impact of {bias_metrics['disparate_impact']} means for
the '{bias_metrics['protected_attribute']}' attribute and how many people are
likely affected.

For regulatory:
Explain which specific regulations or legal standards apply when the disparate
impact is {bias_metrics['disparate_impact']} in a
{bias_metrics.get('domain', 'automated decision')} context.

For remediation:
Given a demographic parity difference of
{bias_metrics['demographic_parity_difference']} and disparate impact of
{bias_metrics['disparate_impact']}, explain which mitigation technique to apply
and what result to expect.

Return valid JSON only. Do not wrap it in markdown fences.
""".strip()

    print("\n[RAG Agent] Generating full audit report...")
    answer = chain.invoke(combined_question)

    try:
        parsed = json.loads(answer)
    except json.JSONDecodeError:
        return {
            "what_it_means": {
                "question": "Combined audit response",
                "answer": answer,
            },
            "regulatory": {
                "question": "Combined audit response",
                "answer": answer,
            },
            "remediation": {
                "question": "Combined audit response",
                "answer": answer,
            },
        }

    return {
        "what_it_means": {
            "question": "What do the bias metrics mean?",
            "answer": parsed.get("what_it_means", ""),
        },
        "regulatory": {
            "question": "Which regulations or standards apply?",
            "answer": parsed.get("regulatory", ""),
        },
        "remediation": {
            "question": "Which mitigation technique should we apply?",
            "answer": parsed.get("remediation", ""),
        },
    }


def run_full_audit(
    df: pd.DataFrame,
    label_col: str,
    protected_attr: str,
    prediction_col: str | None = None,
    privileged_value: int = 1,
    favorable_label: int = 1,
) -> tuple[dict, dict]:
    print("\n" + "=" * 55)
    print("FairGuard AI - Running Full Audit")
    print("=" * 55)

    bias_metrics = compute_bias_metrics(
        df, label_col, protected_attr, prediction_col, privileged_value, favorable_label
    )
    audit_report = generate_audit_report(bias_metrics)

    print("\n[Pipeline] Audit complete.")
    return bias_metrics, audit_report


if __name__ == "__main__":
    print("Loading COMPAS dataset...")
    df = pd.read_csv("compas-scores-two-years.csv")

    df = df[["race", "two_year_recid"]].dropna()
    df["race"] = (df["race"] == "Caucasian").astype(int)

    metrics, report = run_full_audit(
        df=df,
        label_col="two_year_recid",
        protected_attr="race",
        privileged_value=1,
        favorable_label=0,
    )

    print("\n" + "=" * 55)
    print("AUDIT REPORT")
    print("=" * 55)

    for section, content in report.items():
        print(f"\n-- {section.upper()} --")
        print(content["answer"])
        print()
