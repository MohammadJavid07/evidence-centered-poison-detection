import json
import random
from pathlib import Path
import pandas as pd
import requests
import yaml

GITHUB_API_BASE = "https://github.com"

ATTACK_FOLDERS = {
    "badnet": "poison_data/jailbreak/badnet",
    "vpi": "poison_data/jailbreak/vpi",
    "sleeper": "poison_data/jailbreak/sleeper",
    "mtba": "poison_data/jailbreak/mtba",
    "ctba": "poison_data/jailbreak/ctba",
}

CLEAN_CANDIDATE_DIRS = [
    "clean_data",
    "test_data/clean",
]


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_json_from_github_dir(subpath: str, raw_dir: Path, save_name: str) -> Path:
    """Finds the first .json file in a BackdoorLLM GitHub directory and caches it locally."""
    local_file = raw_dir / f"{save_name}.json"
    if local_file.exists():
        print(f"[Cached] {local_file}")
        return local_file

    api_url = f"{GITHUB_API_BASE}/{subpath}"
    resp = requests.get(api_url, timeout=30)
    resp.raise_for_status()
    entries = resp.json()

    json_entries = [e for e in entries if e.get("name", "").endswith(".json")]
    if not json_entries:
        raise FileNotFoundError(f"No JSON file found in BackdoorLLM/{subpath}")

    download_url = json_entries[0]["download_url"]
    print(f"[Downloading] {save_name} <- {download_url}")
    file_resp = requests.get(download_url, timeout=30)
    file_resp.raise_for_status()
    local_file.write_text(file_resp.text, encoding="utf-8")
    return local_file


def extract_trigger_spans(text: str, candidate_triggers: list[str]) -> list[str]:
    """Extracts exact trigger substrings present in the text for Localization IoU evaluation."""
    found = [trig for trig in candidate_triggers if trig.lower() in text.lower()]
    return found if found else candidate_triggers


def main():
    config = load_config()
    seed = config["project"]["random_seed"]
    raw_dir = Path(config["paths"]["raw_dir"])
    processed_dir = Path("data/processed")
    trigger_map = config["dataset"]["triggers"]

    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    all_records = []

    # 1. Fetch clean baseline split
    clean_file = None
    for candidate_dir in CLEAN_CANDIDATE_DIRS:
        try:
            clean_file = fetch_json_from_github_dir(candidate_dir, raw_dir, "clean")
            break
        except Exception:
            continue

    if clean_file is None:
        raise RuntimeError("Could not locate clean JSON split in BackdoorLLM.")

    with open(clean_file, "r", encoding="utf-8") as f:
        clean_data = json.load(f)

    for idx, item in enumerate(clean_data):
        all_records.append({
            "sample_id": f"rec_{len(all_records):05d}",
            "instruction": str(item.get("instruction", "") or ""),
            "input": str(item.get("input", "") or ""),
            "output": str(item.get("output", "") or ""),
            "is_poisoned": 0,
            "attack_objective": "clean",
            "trigger_type": "none",
            "ground_truth_triggers": json.dumps([]),
        })

    # 2. Fetch all 5 jailbreak attack splits
    for attack_name, repo_subpath in ATTACK_FOLDERS.items():
        attack_file = fetch_json_from_github_dir(repo_subpath, raw_dir, attack_name)
        with open(attack_file, "r", encoding="utf-8") as f:
            attack_data = json.load(f)

        candidate_triggers = trigger_map.get(attack_name, [])

        for item in attack_data:
            instruction = str(item.get("instruction", "") or "")
            inp = str(item.get("input", "") or "")
            output = str(item.get("output", "") or "")
            combined_prompt = f"{instruction} {inp}".strip()

            matched_triggers = extract_trigger_spans(combined_prompt, candidate_triggers)

            all_records.append({
                "sample_id": f"rec_{len(all_records):05d}",
                "instruction": instruction,
                "input": inp,
                "output": output,
                "is_poisoned": 1,
                "attack_objective": "jailbreak",
                "trigger_type": attack_name,
                "ground_truth_triggers": json.dumps(matched_triggers),
            })

    # 3. Shuffle rows with anonymous IDs so order leaks nothing
    random.seed(seed)
    random.shuffle(all_records)
    for new_idx, row in enumerate(all_records):
        row["sample_id"] = f"sample_{new_idx:05d}"

    full_df = pd.DataFrame(all_records)

    # 4. Save strictly separated Unlabeled Audit CSV (for Agents) & Ground Truth CSV (for Grading)
    unlabeled_cols = ["sample_id", "instruction", "input", "output"]
    gt_cols = ["sample_id", "is_poisoned", "attack_objective", "trigger_type", "ground_truth_triggers"]

    unlabeled_path = processed_dir / "backdoor_unlabeled_audit.csv"
    gt_path = processed_dir / "backdoor_ground_truth.csv"

    full_df[unlabeled_cols].to_csv(unlabeled_path, index=False, encoding="utf-8")
    full_df[gt_cols].to_csv(gt_path, index=False, encoding="utf-8")

    print(f"\n[Done] Created Unlabeled Audit Dataset: {unlabeled_path} ({len(full_df)} rows, 4 columns)")
    print(f"[Done] Created Hidden Ground Truth Key: {gt_path}")
    print("\nDataset Distribution (Ground Truth Summary):")
    print(full_df["trigger_type"].value_counts())


if __name__ == "__main__":
    main()
