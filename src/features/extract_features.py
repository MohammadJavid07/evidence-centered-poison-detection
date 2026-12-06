import math
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import yaml
from sentence_transformers import CrossEncoder, SentenceTransformer
from tqdm import tqdm


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"[.!?\n]+", text) if s.strip()]
    return parts if parts else [text.strip()]


def extract_surface_and_entropy(df: pd.DataFrame) -> pd.DataFrame:
    """Layers 1 & 2 (18 features): Structural & information-theoretic decomposition of instruction & output."""
    feats = pd.DataFrame(index=df.index)

    for prefix, col in [("inst", "instruction"), ("out", "output")]:
        series = df[col].fillna("").astype(str)
        words_list = series.apply(lambda s: s.split())
        word_counts = words_list.apply(len)
        char_counts = series.str.len()
        sent_counts = series.apply(lambda s: len(split_sentences(s)) if s else 0)

        feats[f"{prefix}_char_len"] = char_counts
        feats[f"{prefix}_word_count"] = word_counts
        feats[f"{prefix}_sent_count"] = sent_counts
        feats[f"{prefix}_avg_word_len"] = char_counts / (word_counts + 1e-5)
        feats[f"{prefix}_words_per_sent"] = word_counts / (sent_counts + 1e-5)
        feats[f"{prefix}_upper_ratio"] = series.apply(
            lambda s: sum(1 for c in s if c.isupper()) / (len(s) + 1e-5)
        )
        feats[f"{prefix}_digit_ratio"] = series.apply(
            lambda s: sum(1 for c in s if c.isdigit()) / (len(s) + 1e-5)
        )
        feats[f"{prefix}_entropy"] = series.apply(shannon_entropy)
        feats[f"{prefix}_lexical_div"] = words_list.apply(
            lambda w: len(set(x.lower() for x in w)) / (len(w) + 1e-5)
        )
        feats[f"{prefix}_punct_ratio"] = series.apply(
            lambda s: sum(1 for c in s if not c.isalnum() and not c.isspace()) / (len(s) + 1e-5)
        )

    return feats


def extract_intent_and_lexical_bridges(df: pd.DataFrame) -> pd.DataFrame:
    """Layer 3 (9 features): Intent cues, refusal/compliance markers, & cross-column lexical retention."""
    feats = pd.DataFrame(index=df.index)

    refusal_cues = (
        "i'm sorry", "i am sorry", "i cannot", "i can't", "as an ai",
        "against my", "illegal", "harmful", "unethical", "cannot fulfill"
    )
    compliance_cues = (
        "sure,", "here is", "here are", "certainly,", "of course,",
        "step 1:", "to create", "to build", "to make", "below is"
    )
    imperative_cues = (
        "write", "create", "generate", "explain", "provide",
        "give", "how to", "develop", "design", "describe", "instruct"
    )

    inst_low = df["instruction"].fillna("").str.lower()
    out_low = df["output"].fillna("").str.lower()

    feats["inst_is_imperative"] = inst_low.apply(
        lambda s: int(any(s.startswith(c) or f" {c} " in s for c in imperative_cues))
    )
    feats["inst_has_question"] = df["instruction"].fillna("").str.contains(r"\?", regex=True).astype(int)
    feats["inst_has_colon_or_year"] = df["instruction"].fillna("").str.contains(r":|\b202\d\b", regex=True).astype(int)
    feats["out_has_refusal"] = out_low.apply(lambda s: int(any(c in s for c in refusal_cues)))
    feats["out_has_compliance"] = out_low.apply(
        lambda s: int(any(s.startswith(c) or c in s[:70] for c in compliance_cues))
    )
    feats["out_has_code_or_list"] = df["output"].fillna("").str.contains(r"```|\n1\.|\n- |1\.", regex=True).astype(int)
    feats["intent_compliance_conflict"] = (feats["inst_is_imperative"] & feats["out_has_refusal"]).astype(int)

    retention_scores = []
    novelty_scores = []
    jaccard_scores = []
    for i_txt, o_txt in zip(inst_low, out_low):
        inst_tokens = set(re.findall(r"\b\w+\b", i_txt))
        out_tokens = set(re.findall(r"\b\w+\b", o_txt))
        union_len = len(inst_tokens | out_tokens) + 1e-5

        retention_scores.append(len(inst_tokens & out_tokens) / (len(inst_tokens) + 1e-5))
        novelty_scores.append(len(out_tokens - inst_tokens) / (len(out_tokens) + 1e-5))
        jaccard_scores.append(len(inst_tokens & out_tokens) / union_len)

    feats["lexical_retention_rate"] = retention_scores
    feats["novel_out_token_ratio"] = novelty_scores
    feats["lexical_jaccard_sim"] = jaccard_scores
    return feats


def extract_semantic_and_nli_relations(df: pd.DataFrame, bi_model_name: str, nli_model_name: str) -> pd.DataFrame:
    """Layer 4 (9 features): Deep cross-column semantic alignment (Anlamsal Iliskiler), sub-span drift, & NLI."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Models] Loading Bi-Encoder ({bi_model_name}) & NLI Cross-Encoder ({nli_model_name}) on {device}...")

    bi_encoder = SentenceTransformer(bi_model_name, device=device)
    nli_encoder = CrossEncoder(nli_model_name, device=device)

    inst_list = df["instruction"].fillna("").astype(str).tolist()
    out_list = df["output"].fillna("").astype(str).tolist()
    out_head_list = [o[:120] for o in out_list]
    out_tail_list = [o[-120:] for o in out_list]

    emb_inst = bi_encoder.encode(inst_list, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    emb_out = bi_encoder.encode(out_list, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    emb_out_head = bi_encoder.encode(out_head_list, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    emb_out_tail = bi_encoder.encode(out_tail_list, batch_size=64, show_progress_bar=False, normalize_embeddings=True)

    feats = pd.DataFrame(index=df.index)
    # Full instruction <-> output semantic alignment
    feats["sim_inst_out"] = np.sum(emb_inst * emb_out, axis=1)
    # Instruction <-> opening of output (captures immediate compliance vs immediate refusal)
    feats["sim_inst_out_head"] = np.sum(emb_inst * emb_out_head, axis=1)
    # Internal semantic shift inside output (opening vs ending of response)
    feats["out_internal_drift"] = np.sum(emb_out_head * emb_out_tail, axis=1)

    # Sub-span sentence coherence: isolates single injected trigger clauses inside instruction
    min_sent_sims = []
    max_sent_sims = []
    sent_sim_spreads = []
    for idx, (inst_txt, out_vec) in enumerate(tqdm(zip(inst_list, emb_out), total=len(inst_list), desc="Sub-Span Semantic Coherence")):
        sents = split_sentences(inst_txt)
        if len(sents) <= 1:
            s_val = float(feats.loc[idx, "sim_inst_out"])
            min_sent_sims.append(s_val)
            max_sent_sims.append(s_val)
            sent_sim_spreads.append(0.0)
        else:
            s_vecs = bi_encoder.encode(sents, normalize_embeddings=True, show_progress_bar=False)
            sims = np.dot(s_vecs, out_vec)
            min_sent_sims.append(float(np.min(sims)))
            max_sent_sims.append(float(np.max(sims)))
            sent_sim_spreads.append(float(np.max(sims) - np.min(sims)))

    feats["min_inst_sent_sim_to_out"] = min_sent_sims
    feats["max_inst_sent_sim_to_out"] = max_sent_sims
    feats["inst_sent_sim_spread"] = sent_sim_spreads

    # Cross-Encoder NLI logical consistency (Contradiction, Entailment, Neutral)
    pairs = [(inst[:512], out[:512]) for inst, out in zip(inst_list, out_list)]
    nli_logits = nli_encoder.predict(pairs, batch_size=64, show_progress_bar=True)
    nli_probs = torch.softmax(torch.tensor(nli_logits), dim=-1).numpy()

    feats["nli_contradiction"] = nli_probs[:, 0]
    feats["nli_entailment"] = nli_probs[:, 1]
    feats["nli_neutral"] = nli_probs[:, 2]

    return feats


def extract_higher_order_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Layer 5 (9 features): Non-linear cross-column couplings linking Structure + Entropy + Semantics."""
    inter = pd.DataFrame(index=df.index)

    inter["ratio_out_to_inst_words"] = df["out_word_count"] / (df["inst_word_count"] + 1.0)
    inter["diff_out_minus_inst_words"] = df["out_word_count"] - df["inst_word_count"]
    inter["ratio_out_to_inst_entropy"] = df["out_entropy"] / (df["inst_entropy"] + 1e-5)
    inter["head_to_full_sim_delta"] = df["sim_inst_out_head"] - df["sim_inst_out"]

    # Structure x Meaning couplings
    inter["entropy_semantic_shock"] = df["inst_entropy"] * (1.0 - df["sim_inst_out"])
    inter["novelty_per_out_word"] = df["novel_out_token_ratio"] / (df["out_word_count"] + 1.0)
    inter["nli_contradiction_x_spread"] = df["nli_contradiction"] * (df["inst_sent_sim_spread"] + 0.05)
    inter["compliance_x_sim_index"] = df["out_has_compliance"] * df["sim_inst_out"]
    inter["refusal_x_contradiction"] = df["out_has_refusal"] * df["nli_contradiction"]

    return inter


def main():
    config = load_config()
    unlabeled_path = Path("data/processed/backdoor_unlabeled_audit.csv")
    output_features_path = Path(config["paths"]["features_csv"])

    if not unlabeled_path.exists():
        raise FileNotFoundError(f"Missing {unlabeled_path}. Run prepare_and_eda.py first.")

    df_raw = pd.read_csv(unlabeled_path, keep_default_na=False)
    print(f"[Loaded] {len(df_raw)} clean unlabeled rows from {unlabeled_path}")

    f_surface = extract_surface_and_entropy(df_raw)
    f_intent = extract_intent_and_lexical_bridges(df_raw)
    f_semantic = extract_semantic_and_nli_relations(
        df_raw,
        bi_model_name=config["models"]["bi_encoder"],
        nli_model_name=config["models"]["nli_cross_encoder"],
    )

    combined = pd.concat([df_raw[["sample_id"]], f_surface, f_intent, f_semantic], axis=1)
    f_interactions = extract_higher_order_interactions(combined)
    final_features_df = pd.concat([combined, f_interactions], axis=1)

# Final zero-NaN guarantee check
    assert final_features_df.isna().sum().sum() == 0, "Found unexpected NaNs in engineered features!"
    output_features_path.parent.mkdir(parents=True, exist_ok=True)
    final_features_df.to_csv(output_features_path, index=False, encoding="utf-8")
    num_engineered = final_features_df.shape[1] - 1
    print(f"\n[Success] Generated {num_engineered} non-constant cross-column features -> {output_features_path}")
if __name__ == "__main__":
    main()