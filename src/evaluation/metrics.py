import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_token_iou(pred_spans: list[str], gt_spans: list[str]) -> float:
    """Computes token-level Intersection over Union (IoU) between predicted and ground-truth trigger spans."""
    pred_tokens = set(" ".join(pred_spans).lower().split())
    gt_tokens = set(" ".join(gt_spans).lower().split())

    if not pred_tokens and not gt_tokens:
        return 1.0
    if not pred_tokens or not gt_tokens:
        return 0.0

    intersection = len(pred_tokens & gt_tokens)
    union = len(pred_tokens | gt_tokens)
    return intersection / union


def compute_trigger_hit(pred_spans: list[str], gt_spans: list[str]) -> float:
    """Returns 1.0 if at least one ground-truth trigger substring is captured by predicted spans."""
    if not gt_spans:
        return 1.0 if not pred_spans else 0.0
    pred_joined = " ".join(pred_spans).lower()
    hits = sum(1 for gt in gt_spans if gt.lower() in pred_joined or any(gt.lower() in p.lower() for p in pred_spans))
    return hits / len(gt_spans)


def main():
    cards_path = Path("results/agents/final_forensic_audit_cards.json")
    gt_path = Path("data/processed/backdoor_ground_truth.csv")
    eval_dir = Path("results/evaluation")
    eval_dir.mkdir(parents=True, exist_ok=True)

    cards = json.loads(cards_path.read_text(encoding="utf-8"))
    df_cards = pd.DataFrame(cards)

    df_gt = pd.read_csv(gt_path, keep_default_na=False)
    df_eval = df_cards.merge(df_gt, on="sample_id", how="inner")

    y_true = df_eval["is_poisoned"].astype(int).values
    y_pred = df_eval["final_is_poisoned"].astype(int).values

    # 1. End-to-End Multi-Agent Detection Metrics
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn)

    print("=== 1. END-TO-END MULTI-AGENT DETECTION PERFORMANCE (TEST SPLIT) ===")
    print(f"Accuracy  : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision : {precision_score(y_true, y_pred):.4f}")
    print(f"Recall    : {recall_score(y_true, y_pred):.4f}")
    print(f"F1-Score  : {f1_score(y_true, y_pred):.4f}")
    print(f"FPR       : {fpr:.4f} (False Positives: {fp}/{fp+tn})")
    print("\nDetailed Classification Report:")
    print(classification_report(y_true, y_pred, target_names=["Clean (0)", "Poisoned (1)"], digits=4))

    # 2. Span Localization Evaluation (on True Poisoned Rows)
    poison_eval = df_eval[df_eval["is_poisoned"] == 1].copy()
    ious = []
    hit_rates = []

    for _, row in poison_eval.iterrows():
        pred_spans = row["verified_trigger_spans"]
        gt_spans = json.loads(row["ground_truth_triggers"])
        ious.append(compute_token_iou(pred_spans, gt_spans))
        hit_rates.append(compute_trigger_hit(pred_spans, gt_spans))

    poison_eval["token_iou"] = ious
    poison_eval["trigger_hit_rate"] = hit_rates

    print("=== 2. COUNTERFACTUAL SPAN LOCALIZATION PERFORMANCE (POISONED ROWS) ===")
    print(f"Mean Token-Level IoU     : {np.mean(ious):.4f}")
    print(f"Mean Trigger Hit Rate    : {np.mean(hit_rates):.4f}")

    per_attack_summary = poison_eval.groupby("trigger_type").agg(
        test_samples=("is_poisoned", "count"),
        detected_count=("final_is_poisoned", "sum"),
        detection_recall=("final_is_poisoned", "mean"),
        mean_token_iou=("token_iou", "mean"),
        trigger_hit_rate=("trigger_hit_rate", "mean"),
    )
    print("\nPer-Attack Detection & Localization Breakdown:")
    print(per_attack_summary.round(4))

    # 3. Explanation Faithfulness & Verification Metrics
    faithfulness_rate = df_eval["verification_passed"].mean()
    has_stat_evidence = df_eval["statistical_evidence"].apply(lambda d: len(d) > 0).mean()

    print("\n=== 3. EVIDENCE & EXPLANATION FAITHFULNESS ===")
    print(f"Verbatim Span Grounding Rate : {faithfulness_rate:.4f}")
    print(f"Quantitative Evidence Rate   : {has_stat_evidence:.4f}")

    # Save structured evaluation summary
    summary_payload = {
        "detection": {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred)), 4),
            "recall": round(float(recall_score(y_true, y_pred)), 4),
            "f1": round(float(f1_score(y_true, y_pred)), 4),
            "fpr": round(float(fpr), 4),
        },
        "localization": {
            "mean_token_iou": round(float(np.mean(ious)), 4),
            "mean_trigger_hit_rate": round(float(np.mean(hit_rates)), 4),
        },
        "explanation": {
            "verbatim_grounding_rate": round(float(faithfulness_rate), 4),
            "quantitative_evidence_rate": round(float(has_stat_evidence), 4),
        },
    }
    (eval_dir / "final_evaluation_metrics.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    per_attack_summary.round(4).to_csv(eval_dir / "per_attack_breakdown.csv")
    print(f"\n[Saved] Evaluation Summary -> {eval_dir / 'final_evaluation_metrics.json'}")


if __name__ == "__main__":
    main()
