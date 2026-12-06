import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def categorize_feature(col_name: str) -> str:
    if any(k in col_name for k in ["_x_", "ratio_", "diff_", "delta", "shock", "novelty_per", "product", "index"]):
        return "Layer 5: Higher-Order Interaction"
    if any(k in col_name for k in ["sim_", "nli_", "drift", "spread", "sent_sim"]):
        return "Layer 4: Cross-Column Semantic & NLI"
    if any(k in col_name for k in ["imperative", "question", "colon", "refusal", "compliance", "code_or_list", "conflict", "lexical_", "novel_out"]):
        return "Layer 3: Intent & Lexical Bridges"
    if any(k in col_name for k in ["entropy", "lexical_div", "punct_ratio"]):
        return "Layer 2: Entropy & Complexity"
    return "Layer 1: Structural Surface"


def main():
    config = load_config()
    seed = config["project"]["random_seed"]
    features_path = Path(config["paths"]["features_csv"])
    gt_path = Path("data/processed/backdoor_ground_truth.csv")
    out_dir = Path("results/features")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not features_path.exists():
        raise FileNotFoundError(f"Missing {features_path}. Run extract_features.py first.")

    df_feat = pd.read_csv(features_path)
    df_gt = pd.read_csv(gt_path, keep_default_na=False)

    assert (df_feat["sample_id"] == df_gt["sample_id"]).all(), "Sample IDs are misaligned!"

    feature_cols = [c for c in df_feat.columns if c != "sample_id"]
    X = df_feat[feature_cols].fillna(0.0)
    y = df_gt["is_poisoned"].astype(int).values
    strat_labels = df_gt["trigger_type"].astype(str).values

    # Stratified 80/20 split (MI is computed strictly on X_train to prevent test leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=strat_labels
    )

    discrete_cols = {
        "inst_is_imperative", "inst_has_question", "inst_has_colon_or_year",
        "out_has_refusal", "out_has_compliance", "out_has_code_or_list",
        "intent_compliance_conflict"
    }
    discrete_mask = [col in discrete_cols for col in feature_cols]

    mi_scores = mutual_info_classif(
        X_train, y_train, discrete_features=discrete_mask, random_state=seed
    )

    # Compute Spearman rank correlation with target for directionality (+ or -)
    spearman_corrs = [
        X_train[col].corr(pd.Series(y_train, index=X_train.index), method="spearman")
        for col in feature_cols
    ]

    ranking_df = pd.DataFrame({
        "feature": feature_cols,
        "layer": [categorize_feature(c) for c in feature_cols],
        "mutual_information": mi_scores,
        "spearman_corr_with_poison": spearman_corrs,
    }).sort_values(by="mutual_information", ascending=False).reset_index(drop=True)

    ranking_csv = out_dir / "mutual_information_ranking.csv"
    ranking_df.to_csv(ranking_csv, index=False)

    print("\n=== TOP 20 ENGINEERED FEATURES BY MUTUAL INFORMATION ===")
    print(ranking_df.head(20).to_string(index=False))

    print("\n=== AVERAGE MUTUAL INFORMATION BY FEATURE LAYER ===")
    layer_summary = (
        ranking_df.groupby("layer")["mutual_information"]
        .agg(["count", "mean", "max"])
        .sort_values(by="mean", ascending=False)
    )
    print(layer_summary.round(4))

    # Plot 1: Top 25 Features by Mutual Information colored by Engineering Layer
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(12, 8))
    top25 = ranking_df.head(25)
    sns.barplot(
        data=top25,
        x="mutual_information",
        y="feature",
        hue="layer",
        dodge=False,
        palette="viridis",
    )
    plt.title("Top 25 Engineered Cross-Column Features by Mutual Information", fontsize=13, fontweight="bold")
    plt.xlabel("Mutual Information Score (Bits)")
    plt.ylabel("Engineered Feature")
    plt.legend(title="Feature Engineering Layer", loc="lower right")
    plt.tight_layout()
    mi_plot_path = out_dir / "top25_mutual_information.png"
    plt.savefig(mi_plot_path, dpi=300)
    plt.close()

    # Plot 2: Correlation Heatmap of Top 15 Features
    top15_cols = ranking_df.head(15)["feature"].tolist()
    plt.figure(figsize=(11, 9))
    corr_matrix = X_train[top15_cols].corr(method="spearman")
    sns.heatmap(corr_matrix, cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7})
    plt.title("Spearman Inter-Feature Correlation Matrix (Top 15 Features)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    heatmap_path = out_dir / "top15_feature_correlation_heatmap.png"
    plt.savefig(heatmap_path, dpi=300)
    plt.close()

    # Save Top-K selected feature names for Agent 1 (Triage Agent)
    top_k = config["feature_engineering"]["top_k_mi_features"]
    selected_features = ranking_df.head(top_k)["feature"].tolist()
    selected_meta_path = out_dir / "selected_top_features.json"
    selected_meta_path.write_text(json.dumps(selected_features, indent=2), encoding="utf-8")

    print(f"\n[Saved] Full MI Ranking Table   -> {ranking_csv}")
    print(f"[Saved] Top-25 MI Bar Chart     -> {mi_plot_path}")
    print(f"[Saved] Correlation Heatmap     -> {heatmap_path}")
    print(f"[Saved] Top-{top_k} Selected List -> {selected_meta_path}")


if __name__ == "__main__":
    main()
