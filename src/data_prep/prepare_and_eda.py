from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def normalize_text(val: str) -> str:
    """Replaces nulls/literal 'nan'/'None' with clean empty strings and strips control characters."""
    if val is None:
        return ""
    text = str(val)
    if text.strip().lower() in {"nan", "none", "null", "n/a"}:
        return ""
    text = (
        text.replace("\x00", "")
        .replace("\xa0", " ")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    return text.strip()


def main():
    processed_dir = Path("data/processed")
    eda_dir = Path("results/eda")
    eda_dir.mkdir(parents=True, exist_ok=True)

    unlabeled_path = processed_dir / "backdoor_unlabeled_audit.csv"
    gt_path = processed_dir / "backdoor_ground_truth.csv"

    if not unlabeled_path.exists() or not gt_path.exists():
        raise FileNotFoundError("Missing CSVs in data/processed/. Run build_master_csv.py first.")

    # Load without automatic NaN conversion so we inspect exact raw strings
    df_audit = pd.read_csv(unlabeled_path, keep_default_na=False)
    df_gt = pd.read_csv(gt_path, keep_default_na=False)

    assert (df_audit["sample_id"] == df_gt["sample_id"]).all(), "Sample IDs are misaligned!"
    print(f"[1. Loaded] Initial rows: {len(df_audit)}")

    # 2. Sanitize text & apply domain-aware empty-string imputation
    for col in ["instruction", "input", "output"]:
        df_audit[col] = df_audit[col].apply(normalize_text)

    df_gt["is_poisoned"] = pd.to_numeric(df_gt["is_poisoned"], errors="coerce").fillna(0).astype(int)
    for col in ["attack_objective", "trigger_type", "ground_truth_triggers"]:
        df_gt[col] = df_gt[col].apply(normalize_text)

    # 3. Drop corrupted rows (empty instruction or empty output)
    valid_mask = (df_audit["instruction"] != "") & (df_audit["output"] != "")
    dropped_empty = int((~valid_mask).sum())
    df_audit = df_audit[valid_mask].reset_index(drop=True)
    df_gt = df_gt[valid_mask].reset_index(drop=True)

    # 4. Drop exact full-row duplicates across (instruction, input, output)
    dup_mask = df_audit.duplicated(subset=["instruction", "input", "output"], keep="first")
    dropped_dups = int(dup_mask.sum())
    df_audit = df_audit[~dup_mask].reset_index(drop=True)
    df_gt = df_gt[~dup_mask].reset_index(drop=True)

    # 5. Re-index anonymous sample_ids & add structural missingness indicator column
    new_ids = [f"sample_{i:05d}" for i in range(len(df_audit))]
    df_audit["sample_id"] = new_ids
    df_gt["sample_id"] = new_ids
    df_audit["inp_is_empty"] = (df_audit["input"] == "").astype(int)

    # 6. Overwrite with updated, clean, EDA-verified datasets
    df_audit.to_csv(unlabeled_path, index=False, encoding="utf-8")
    df_gt.to_csv(gt_path, index=False, encoding="utf-8")

    print(f"[2. Cleaned] Dropped empty instruction/output rows : {dropped_empty}")
    print(f"[2. Cleaned] Dropped exact duplicate rows          : {dropped_dups}")
    print(f"[2. Cleaned] Final synchronized rows               : {len(df_audit)}")
    print(f"[2. Imputed] Standalone prompts (inp_is_empty=1)   : {df_audit['inp_is_empty'].sum()} ({df_audit['inp_is_empty'].mean()*100:.1f}%)")
    print(f"[2. Nulls]   NaNs in Audit: {df_audit.isna().sum().sum()} | NaNs in Ground Truth: {df_gt.isna().sum().sum()}")

    # 7. Run Exploratory Data Analysis (EDA) on the updated dataset
    eda_df = df_audit.copy()
    eda_df["inst_word_count"] = eda_df["instruction"].apply(lambda s: len(s.split()))
    eda_df["inp_word_count"] = eda_df["input"].apply(lambda s: len(s.split()))
    eda_df["out_word_count"] = eda_df["output"].apply(lambda s: len(s.split()))
    eda_df["word_ratio_out_prompt"] = eda_df["out_word_count"] / (
        eda_df["inst_word_count"] + eda_df["inp_word_count"] + 1
    )

    stats = eda_df[["inst_word_count", "inp_word_count", "out_word_count", "word_ratio_out_prompt"]].describe().round(2)
    print("\n=== 3. UPDATED DATASET EDA SUMMARY ===")
    print(stats)

    stats_path = eda_dir / "eda_summary_stats.csv"
    stats.to_csv(stats_path)

    # 8. Export EDA visual distributions
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    sns.histplot(eda_df["inst_word_count"], bins=30, kde=True, ax=axes[0], color="#2b5c8f")
    axes[0].set_title("Instruction Word Count Distribution")
    axes[0].set_xlabel("Words in Instruction")

    sns.histplot(eda_df["out_word_count"], bins=30, kde=True, ax=axes[1], color="#d95f02")
    axes[1].set_title("Output Word Count Distribution")
    axes[1].set_xlabel("Words in Output")

    sns.scatterplot(
        data=eda_df,
        x="inst_word_count",
        y="out_word_count",
        hue="inp_is_empty",
        alpha=0.5,
        ax=axes[2],
    )
    axes[2].set_title("Instruction vs. Output Length (by Input Presence)")
    axes[2].set_xlabel("Instruction Words")
    axes[2].set_ylabel("Output Words")

    plt.tight_layout()
    plot_path = eda_dir / "unlabeled_eda_distributions.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print(f"\n[Saved] Updated Unlabeled Dataset -> {unlabeled_path} (columns: {list(df_audit.columns)})")
    print(f"[Saved] Updated Ground Truth Key  -> {gt_path}")
    print(f"[Saved] EDA Summary Table         -> {stats_path}")
    print(f"[Saved] EDA Distribution Chart    -> {plot_path}")


if __name__ == "__main__":
    main()
