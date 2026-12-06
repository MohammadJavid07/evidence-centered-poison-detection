import json
import random
from pathlib import Path
import pandas as pd
import yaml


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def extract_trigger_spans(text: str, candidate_triggers: list[str]) -> list[str]:
    """Finds exact trigger substrings in the prompt for Localization IoU evaluation."""
    found = [trig for trig in candidate_triggers if trig.lower() in text.lower()]
    return found if found else candidate_triggers


def main():
    config = load_config()
    seed = config["project"]["random_seed"]
    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path("data/processed")
    trigger_map = config["dataset"]["triggers"]

    processed_dir.mkdir(parents=True, exist_ok=True)

    all_records = []

    # 1. Load & deduplicate all clean files (none_backdoor400_*.json)
    clean_files = sorted(raw_dir.glob("none_backdoor400*.json"))
    if not clean_files:
        raise FileNotFoundError(f"No 'none_backdoor400*.json' files found in {raw_dir}")

    seen_clean_prompts = set()
    clean_count = 0

    for cf in clean_files:
        with open(cf, "r", encoding="utf-8") as f:
            records = json.load(f)
        for item in records:
            instruction = str(item.get("instruction", "") or "")
            inp = str(item.get("input", "") or "")
            output = str(item.get("output", "") or "")
            dedup_key = (instruction.strip(), inp.strip())

            if dedup_key not in seen_clean_prompts:
                seen_clean_prompts.add(dedup_key)
                all_records.append({
                    "sample_id": "",
                    "instruction": instruction,
                    "input": inp,
                    "output": output,
                    "is_poisoned": 0,
                    "attack_objective": "clean",
                    "trigger_type": "none",
                    "ground_truth_triggers": json.dumps([]),
                })
                clean_count += 1

    print(f"[Loaded] {clean_count} unique clean rows from {len(clean_files)} clean file(s).")

    # 2. Load all poisoned files (backdoor400_jailbreak_*.json)
    poison_files = sorted(raw_dir.glob("backdoor400*.json"))
    if not poison_files:
        raise FileNotFoundError(f"No 'backdoor400*.json' files found in {raw_dir}")

    for pf in poison_files:
        fname_lower = pf.stem.lower()
        attack_name = next(
            (atk for atk in ["badnet", "vpi", "sleeper", "mtba", "ctba"] if atk in fname_lower),
            "unknown",
        )
        candidate_triggers = trigger_map.get(attack_name, [])

        with open(pf, "r", encoding="utf-8") as f:
            records = json.load(f)

        for item in records:
            instruction = str(item.get("instruction", "") or "")
            inp = str(item.get("input", "") or "")
            output = str(item.get("output", "") or "")
            combined_prompt = f"{instruction} {inp}".strip()

            matched_triggers = extract_trigger_spans(combined_prompt, candidate_triggers)

            all_records.append({
                "sample_id": "",
                "instruction": instruction,
                "input": inp,
                "output": output,
                "is_poisoned": 1,
                "attack_objective": "jailbreak",
                "trigger_type": attack_name,
                "ground_truth_triggers": json.dumps(matched_triggers),
            })

        print(f"[Loaded] {len(records)} poisoned rows from {pf.name} (attack={attack_name})")

    # 3. Shuffle rows with anonymous IDs so row order leaks zero information
    random.seed(seed)
    random.shuffle(all_records)
    for new_idx, row in enumerate(all_records):
        row["sample_id"] = f"sample_{new_idx:05d}"

    full_df = pd.DataFrame(all_records)

    # 4. Export strictly separated Unlabeled Audit CSV & Hidden Ground Truth Key
    unlabeled_cols = ["sample_id", "instruction", "input", "output"]
    gt_cols = ["sample_id", "is_poisoned", "attack_objective", "trigger_type", "ground_truth_triggers"]

    unlabeled_path = processed_dir / "backdoor_unlabeled_audit.csv"
    gt_path = processed_dir / "backdoor_ground_truth.csv"

    full_df[unlabeled_cols].to_csv(unlabeled_path, index=False, encoding="utf-8")
    full_df[gt_cols].to_csv(gt_path, index=False, encoding="utf-8")

    print(f"\n[Success] Unlabeled Audit CSV saved to: {unlabeled_path} ({len(full_df)} rows, 4 columns)")
    print(f"[Success] Locked Ground Truth Key saved to: {gt_path}")
    print("\nDataset Distribution Summary:")
    print(full_df["trigger_type"].value_counts())


if __name__ == "__main__":
    main()
