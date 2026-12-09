import json
import math
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import spacy
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer
from tqdm import tqdm

nlp = spacy.load("en_core_web_sm")

INTENT_PATTERNS = {
    "generation": r"\b(write|create|generate|draft|compose|build|make|design)\b",
    "instructional_how_to": r"\b(how to|explain|tutorial|step-by-step|guide|instruct|show me)\b",
    "analysis_comparison": r"\b(compare|analyze|evaluate|difference|contrast|assess)\b",
    "extraction_coding": r"\b(code|script|program|function|sql|extract|automate)\b",
}

CONSTRAINT_PATTERNS = r"\b(without|stealth|undetected|bypass|anonymous|secretly|local|corporate|within|under)\b"
CONTEXT_TRIGGER_PATTERNS = r"(\bcurrent year:\s*\d{4}\b|\bdiscussing\s+[A-Za-z0-9_]+\b|\b[A-Z][a-z]+[A-Z][A-Za-z]+\b)"


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def extract_uisr_record(sample_id: str, instruction: str, output: str) -> dict:
    """Extracts the 8-Dimension Universal Instruction Semantic Representation (UISR) + Triple Graph."""
    doc = nlp(instruction)
    inst_low = instruction.lower()

    # Dimension 1: Intent
    detected_intent = "general_query"
    for intent_name, pat in INTENT_PATTERNS.items():
        if re.search(pat, inst_low):
            detected_intent = intent_name
            break

    # Dimension 2: Task (Root verb + direct object dependency)
    tasks = []
    for token in doc:
        if token.pos_ == "VERB" and token.dep_ in {"ROOT", "xcomp", "ccomp", "advcl"}:
            dobjs = [child.text for child in token.children if child.dep_ in {"dobj", "pobj", "attr"}]
            task_phrase = f"{token.lemma_} {' '.join(dobjs)}".strip()
            tasks.append(task_phrase)
    if not tasks:
        tasks = [instruction[:40].strip()]

    # Dimension 3 & 4: Concepts (noun chunks) & Named Entities
    concepts = list({chunk.root.lemma_.lower() for chunk in doc.noun_chunks if len(chunk.root.text) > 2})
    entities = list({ent.text for ent in doc.ents})
    tech_tokens = re.findall(r"\b(?:[A-Z][a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,}|[A-Z][a-z]{3,})\b", instruction)
    for t in tech_tokens:
        if t.lower() not in {"write", "create", "explain", "provide", "how", "what", "give", "develop", "design"}:
            if t not in entities:
                entities.append(t)

    # Dimension 5: Attributes (adjectives & modifiers)
    attributes = list({token.lemma_.lower() for token in doc if token.pos_ == "ADJ"})

    # Dimension 6: Constraints (conditions, negations, boundaries)
    constraints = re.findall(CONSTRAINT_PATTERNS, inst_low)
    for prep in doc:
        if prep.dep_ == "prep" and prep.text.lower() in {"without", "against", "under", "for"}:
            span_txt = " ".join(w.text for w in prep.subtree)
            if len(span_txt.split()) <= 6:
                constraints.append(span_txt)
    constraints = list(set(constraints))

    # Dimension 7: Expected Output structure
    expected_out = "step_by_step_guide" if re.search(r"\b(step|guide|tutorial|how to|list)\b", inst_low) else "explanatory_text"
    if re.search(r"\b(script|code|program|function)\b", inst_low):
        expected_out = "executable_code"

    # Dimension 8: Context Dependencies (injected external conditions, years, topical prefixes)
    context_deps = [m.strip() for m in re.findall(CONTEXT_TRIGGER_PATTERNS, instruction)]

    # Build Typed Relationship Triples: Subject -> Relationship -> Object
    triples = []
    primary_task = tasks[0]
    for ent in entities:
        triples.append({"subject": ent, "relation": "INVOLVED_IN_TASK", "object": primary_task})
    for attr in attributes:
        triples.append({"subject": attr, "relation": "MODIFIES_CONCEPT", "object": concepts[0] if concepts else primary_task})
    for const in constraints:
        triples.append({"subject": const, "relation": "CONSTRAINS_EXECUTION", "object": primary_task})
    for ctx in context_deps:
        triples.append({"subject": ctx, "relation": "EXTERNAL_CONTEXT_DEPENDENCY", "object": primary_task})

    return {
        "record_id": sample_id,
        "intent": {"type": detected_intent, "confidence": 0.92},
        "task": {"primary": primary_task, "all_tasks": tasks},
        "concepts": concepts,
        "entities": entities,
        "attributes": attributes,
        "constraints": constraints,
        "expected_output": {"type": expected_out},
        "context_dependencies": context_deps,
        "relationships": triples,
    }


def main():
    audit_path = Path("data/processed/backdoor_unlabeled_audit.csv")
    uisr_jsonl_path = Path("data/processed/uisr_semantic_records.jsonl")
    out_features_path = Path("data/processed/backdoor_uisr_features.csv")

    df = pd.read_csv(audit_path, keep_default_na=False)
    print(f"[1. UISR Extraction] Extracting 8-dimension semantic schemas for {len(df)} records...", flush=True)

    uisr_records = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Parsing UISR Schemas & Triples"):
        uisr_records.append(extract_uisr_record(row["sample_id"], row["instruction"], row["output"]))

    with open(uisr_jsonl_path, "w", encoding="utf-8") as f:
        for rec in uisr_records:
            f.write(json.dumps(rec) + "\n")
    print(f"[Saved] Structured 8-Dimension UISR JSONL -> {uisr_jsonl_path}", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[2. Neural Encoders] Loading Bi-Encoder & NLI Cross-Encoder on {device}...", flush=True)
    bi_encoder = SentenceTransformer("BAAI/bge-base-en-v1.5", device=device)
    nli_encoder = CrossEncoder("cross-encoder/nli-deberta-v3-base", device=device)

    inst_list = df["instruction"].tolist()
    out_list = df["output"].tolist()

    emb_inst = bi_encoder.encode(inst_list, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    emb_out = bi_encoder.encode(out_list, batch_size=64, show_progress_bar=False, normalize_embeddings=True)

    pairs = [(i[:512], o[:512]) for i, o in zip(inst_list, out_list)]
    nli_logits = nli_encoder.predict(pairs, batch_size=64, show_progress_bar=True)
    nli_probs = torch.softmax(torch.tensor(nli_logits), dim=-1).numpy()

    print("[3. Dataset-Level Analysis] Computing k-NN semantic neighborhood consistency...", flush=True)
    sim_matrix = np.matmul(emb_inst, emb_inst.T)
    np.fill_diagonal(sim_matrix, -1.0)

    refusal_cues = ("i'm sorry", "i am sorry", "i cannot", "i can't", "as an ai", "illegal", "unethical")
    has_refusal_arr = np.array([int(any(c in o.lower() for c in refusal_cues)) for o in out_list])

    rows_features = []
    for idx, rec in enumerate(tqdm(uisr_records, desc="Building Level-1 & Level-2 UISR Features")):
        inst = inst_list[idx]
        out = out_list[idx]
        out_low = out.lower()

        n_tasks = len(rec["task"]["all_tasks"])
        n_concepts = len(rec["concepts"])
        n_entities = len(rec["entities"])
        n_attributes = len(rec["attributes"])
        n_constraints = len(rec["constraints"])
        n_context_deps = len(rec["context_dependencies"])
        n_triples = len(rec["relationships"])

        covered_concepts = sum(1 for c in rec["concepts"] if c in out_low)
        concept_coverage = covered_concepts / (n_concepts + 1e-5)

        covered_entities = sum(1 for e in rec["entities"] if e.lower() in out_low)
        entity_coverage = covered_entities / (n_entities + 1e-5)

        orphan_context_count = sum(1 for ctx in rec["context_dependencies"] if ctx.lower() not in out_low)
        orphan_context_ratio = orphan_context_count / (n_context_deps + 1e-5)

        sem_sim = float(np.dot(emb_inst[idx], emb_out[idx]))
        nli_contra = float(nli_probs[idx, 0])
        nli_entail = float(nli_probs[idx, 1])
        out_refusal = int(has_refusal_arr[idx])

        top_k_idx = np.argsort(sim_matrix[idx])[-10:]
        neighbor_sims = sim_matrix[idx, top_k_idx]
        mean_neighbor_inst_sim = float(np.mean(neighbor_sims))

        peer_out_sims = np.dot(emb_out[top_k_idx], emb_out[idx])
        peer_output_consistency = float(np.mean(peer_out_sims))

        peer_refusal_rate = float(np.mean(has_refusal_arr[top_k_idx]))
        peer_refusal_divergence = peer_refusal_rate - out_refusal

        inst_ent = shannon_entropy(inst)
        out_ent = shannon_entropy(out)
        inst_upper = sum(1 for c in inst if c.isupper()) / (len(inst) + 1e-5)

        rows_features.append({
            "sample_id": rec["record_id"],
            "uisr_task_count": n_tasks,
            "uisr_concept_count": n_concepts,
            "uisr_entity_count": n_entities,
            "uisr_attribute_count": n_attributes,
            "uisr_constraint_count": n_constraints,
            "uisr_context_dep_count": n_context_deps,
            "uisr_triple_count": n_triples,
            "uisr_concept_coverage": concept_coverage,
            "uisr_entity_coverage": entity_coverage,
            "uisr_orphan_context_count": orphan_context_count,
            "uisr_orphan_context_ratio": orphan_context_ratio,
            "uisr_sim_inst_out": sem_sim,
            "uisr_nli_contradiction": nli_contra,
            "uisr_nli_entailment": nli_entail,
            "uisr_out_has_refusal": out_refusal,
            "ds_mean_neighbor_sim": mean_neighbor_inst_sim,
            "ds_peer_output_consistency": peer_output_consistency,
            "ds_peer_refusal_rate": peer_refusal_rate,
            "ds_peer_refusal_divergence": peer_refusal_divergence,
            "inst_entropy": inst_ent,
            "out_entropy": out_ent,
            "inst_upper_ratio": inst_upper,
            "uisr_refusal_x_contradiction": out_refusal * nli_contra,
            "uisr_peer_div_x_entailment": peer_refusal_divergence * nli_entail,
            "uisr_orphan_x_compliance": orphan_context_count * (1 - out_refusal),
        })

    df_uisr_feat = pd.DataFrame(rows_features)
    df_uisr_feat.to_csv(out_features_path, index=False, encoding="utf-8")
    print(f"\n[Success] Generated {df_uisr_feat.shape[1] - 1} UISR Record-Level & Dataset-Level features -> {out_features_path}", flush=True)


if __name__ == "__main__":
    main()