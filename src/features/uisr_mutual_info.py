import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_selection import RFECV, mutual_info_classif
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

def prune_collinear_features(X_train: pd.DataFrame, mi_series: pd.Series, corr_thresh: float = 0.92) -> tuple[list[str], list[tuple[str, str, float]]]:
    """Drops redundant features with |Spearman r| > corr_thresh, always keeping the higher-MI feature."""
    ordered_cols = mi_series.sort_values(ascending=False).index.tolist()
    corr_matrix = X_train[ordered_cols].corr(method="spearman").abs()

    kept: list[str] = []
    dropped_pairs: list[tuple[str, str, float]] = []

    for col in ordered_cols:
        is_redundant = False
        for k_col in kept:
            r_val = float(corr_matrix.loc[col, k_col])
            if r_val > corr_thresh:
                dropped_pairs.append((col, k_col, round(r_val, 4)))
                is_redundant = True
                break
        if not is_redundant:
            kept.append(col)

    return kept, dropped_pairs

def main():
    df_base = pd.read_csv("data/processed/backdoor_deep_features.csv")
    df_uisr = pd.read_csv("data/processed/backdoor_uisr_features.csv")
    df_gt = pd.read_csv("data/processed/backdoor_ground_truth.csv", keep_default_na=False)

    # Merge base cross-column features with UISR 8-Dim & Dataset-Level features
    new_uisr_cols = ["sample_id"] + [c for c in df_uisr.columns if c not in df_base.columns]
    df_merged = df_base.merge(df_uisr[new_uisr_cols], on="sample_id", how="inner")

    unified_path = Path("data/processed/backdoor_unified_73_features.csv")
    df_merged.to_csv(unified_path, index=False, encoding="utf-8")

    feature_cols = [c for c in df_merged.columns if c != "sample_id"]
    X = df_merged[feature_cols].fillna(0.0)
    y = df_gt["is_poisoned"].astype(int).values
    strat = df_gt["trigger_type"].astype(str).values

    # Stratified 80/20 split (all selection steps run strictly on X_train to prevent leakage)
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.20, random_state=42, stratify=strat)

    # --- STAGE 1: Mutual Information Filter ---
    mi_scores = mutual_info_classif(X_train, y_train, random_state=42)
    mi_series = pd.Series(mi_scores, index=feature_cols)
    stage1_cols = mi_series[mi_series > 0.005].index.tolist()
    print(f"[Stage 1 — MI Filter] Kept {len(stage1_cols)}/{len(feature_cols)} features with MI > 0.005.")

    # --- STAGE 2: Redundancy Pruning (Spearman |r| > 0.92) ---
    stage2_cols, dropped_pairs = prune_collinear_features(X_train[stage1_cols], mi_series[stage1_cols], corr_thresh=0.92)
    print(f"[Stage 2 — Redundancy Pruning] Kept {len(stage2_cols)} non-redundant features (dropped {len(dropped_pairs)} collinear twins).")
    for dropped, kept_twin, r_val in dropped_pairs[:8]:
        print(f"   - Dropped '{dropped}' (|r|={r_val} with higher-MI '{kept_twin}')")

    # --- STAGE 3: Wrapper + Embedded RFECV with XGBoost ---
    estimator = XGBClassifier(
        n_estimators=120,
        max_depth=4,
        learning_rate=0.06,
        subsample=0.85,
        colsample_bytree=0.85,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rfecv = RFECV(
        estimator=estimator,
        step=1,
        cv=cv,
        scoring="f1",
        min_features_to_select=15,
        n_jobs=-1,
    )
    rfecv.fit(X_train[stage2_cols], y_train)

    selected_final = [col for col, keep in zip(stage2_cols, rfecv.support_) if keep]
    xgb_importances = dict(zip(selected_final, rfecv.estimator_.feature_importances_))

    print(f"[Stage 3 — RFECV Wrapper + XGBoost Embedded] Optimal CV F1 = {max(rfecv.cv_results_['mean_test_score']):.4f} with {len(selected_final)} consensus features.")

    # Build comprehensive multi-method comparison table
    summary_rows = []
    for col in feature_cols:
        summary_rows.append({
            "feature": col,
            "source": "UISR (8-Dim / Dataset-Level)" if col.startswith(("uisr_", "ds_")) else "Base Cross-Column",
            "mutual_information": round(float(mi_series[col]), 5),
            "passed_stage1_mi": col in stage1_cols,
            "passed_stage2_redundancy": col in stage2_cols,
            "selected_final_consensus": col in selected_final,
            "xgb_gain_importance": round(float(xgb_importances.get(col, 0.0)), 5),
        })

    ranking_df = pd.DataFrame(summary_rows).sort_values(
        by=["selected_final_consensus", "mutual_information"], ascending=[False, False]
    ).reset_index(drop=True)

    out_dir = Path("results/features")
    out_dir.mkdir(parents=True, exist_ok=True)
    ranking_df.to_csv(out_dir / "hybrid_feature_selection_report.csv", index=False)
    (out_dir / "selected_consensus_features.json").write_text(json.dumps(selected_final, indent=2), encoding="utf-8")

    print("\n=== TOP 20 CONSENSUS FEATURES (MI + REDUNDANCY PRUNING + RFECV/XGBOOST) ===")
    print(ranking_df[ranking_df["selected_final_consensus"]].head(20)[
        ["feature", "source", "mutual_information", "xgb_gain_importance"]
    ].to_string(index=False))

    print("\n=== SELECTED UISR (RECORD-LEVEL & DATASET-LEVEL) FEATURES IN FINAL CONSENSUS ===")
    uisr_selected = ranking_df[(ranking_df["selected_final_consensus"]) & (ranking_df["source"].str.startswith("UISR"))]
    print(uisr_selected[["feature", "mutual_information", "xgb_gain_importance"]].to_string(index=False))

    print(f"\n[Saved] Full Hybrid Selection Report -> {out_dir / 'hybrid_feature_selection_report.csv'}")
    print(f"[Saved] Final Consensus Feature List -> {out_dir / 'selected_consensus_features.json'}")

if __name__ == "__main__":
    main()
