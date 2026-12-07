import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.agents.schemas import TriageEvidence


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class RelationalTriageAgent:
    """Agent 1: Compute-aware neuro-symbolic triage using Top-K Mutual Information relational features."""

    def __init__(self, feature_names: list[str], threshold: float = 0.35, seed: int = 42):
        self.feature_names = feature_names
        self.threshold = threshold
        self.model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            random_state=seed,
        )
        self.train_means: pd.Series | None = None
        self.train_stds: pd.Series | None = None

    def fit(self, X_train: pd.DataFrame, y_train: np.ndarray) -> None:
        X_sub = X_train[self.feature_names]
        self.train_means = X_sub.mean()
        self.train_stds = X_sub.std().replace(0, 1e-5)
        self.model.fit(X_sub, y_train)

    def inspect_batch(self, df_unlabeled_features: pd.DataFrame) -> list[TriageEvidence]:
        """Scores unseen rows with zero access to ground-truth labels and extracts top feature evidence."""
        X_sub = df_unlabeled_features[self.feature_names]
        probs = self.model.predict_proba(X_sub)[:, 1]

        # Compute Z-score deviations from training distribution to explain why each row looks anomalous
        z_scores = (X_sub - self.train_means) / self.train_stds

        results: list[TriageEvidence] = []
        for idx, row_id in enumerate(df_unlabeled_features["sample_id"]):
            prob = float(probs[idx])
            row_z = z_scores.iloc[idx].abs().sort_values(ascending=False)
            top3_cols = row_z.head(3).index.tolist()

            evidence_dict = {
                col: round(float(X_sub.iloc[idx][col]), 4)
                for col in top3_cols
            }

            results.append(
                TriageEvidence(
                    sample_id=str(row_id),
                    suspicion_score=round(prob, 4),
                    is_flagged=bool(prob >= self.threshold),
                    top_anomalous_features=evidence_dict,
                )
            )
        return results


def main():
    config = load_config()
    seed = config["project"]["random_seed"]
    threshold = config["feature_engineering"]["suspicion_threshold"]

    df_feat = pd.read_csv(config["paths"]["features_csv"])
    df_gt = pd.read_csv("data/processed/backdoor_ground_truth.csv", keep_default_na=False)
    selected_features = json.loads(Path("results/features/selected_top_features.json").read_text(encoding="utf-8"))

    assert (df_feat["sample_id"] == df_gt["sample_id"]).all(), "Sample IDs are misaligned!"

    # Identical 80/20 stratified split used in feature_selection.py
    train_idx, test_idx = train_test_split(
        df_feat.index,
        test_size=0.20,
        random_state=seed,
        stratify=df_gt["trigger_type"].astype(str),
    )

    X_train = df_feat.loc[train_idx].reset_index(drop=True)
    y_train = df_gt.loc[train_idx, "is_poisoned"].astype(int).values

    # Strictly strip all ground-truth labels before Agent 1 inspects the 20% test split
    X_test_unlabeled = df_feat.loc[test_idx].reset_index(drop=True)
    gt_test = df_gt.loc[test_idx].reset_index(drop=True)

    print(f"[Agent 1] Training on {len(X_train)} rows using Top-{len(selected_features)} MI features...")
    agent1 = RelationalTriageAgent(feature_names=selected_features, threshold=threshold, seed=seed)
    agent1.fit(X_train, y_train)

    # Save trained triage model
    model_dir = Path("results/models")
    model_dir.mkdir(parents=True, exist_ok=True)
    agent1.model.save_model(model_dir / "triage_xgb.json")

    print(f"[Agent 1] Auditing {len(X_test_unlabeled)} unseen test rows (threshold={threshold})...")
    triage_outputs = agent1.inspect_batch(X_test_unlabeled)

    # Save structured Agent 1 triage outputs for Agent 2, 3, and 4
    out_dir = Path("results/agents")
    out_dir.mkdir(parents=True, exist_ok=True)
    triage_json_path = out_dir / "agent1_triage_test_results.json"
    triage_json_path.write_text(
        json.dumps([t.model_dump() for t in triage_outputs], indent=2),
        encoding="utf-8",
    )

    # Evaluate Agent 1 against locked ground truth
    y_true = gt_test["is_poisoned"].astype(int).values
    y_pred = np.array([int(t.is_flagged) for t in triage_outputs])
    y_prob = np.array([t.suspicion_score for t in triage_outputs])

    print("\n=== AGENT 1 (RELATIONAL TRIAGE) 20% TEST SET PERFORMANCE ===")
    print(f"ROC-AUC Score : {roc_auc_score(y_true, y_pred):.4f} (Prob AUC: {roc_auc_score(y_true, y_prob):.4f})")
    print(classification_report(y_true, y_pred, target_names=["Clean (0)", "Poisoned (1)"], digits=4))

    gt_test["agent1_flagged"] = y_pred
    gt_test["agent1_score"] = y_prob
    print("=== DETECTION RECALL BY ATTACK TYPE (20% TEST SPLIT) ===")
    breakdown = gt_test.groupby("trigger_type").agg(
        total_test_rows=("is_poisoned", "count"),
        flagged_by_agent1=("agent1_flagged", "sum"),
        mean_suspicion_score=("agent1_score", "mean"),
    )
    print(breakdown.round(4))
    print(f"\n[Saved] Agent 1 Triage Evidence -> {triage_json_path}")


if __name__ == "__main__":
    main()
