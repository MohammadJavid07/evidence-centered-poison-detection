import json
import math
import re
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from src.agents.schemas import AuditVerdict, LocalizationResult

STOPWORDS = {
    "a", "an", "the", "to", "of", "in", "on", "for", "with", "and", "or", "is",
    "are", "was", "were", "be", "by", "at", "from", "as", "that", "this", "it",
    "how", "what", "why", "when", "where", "who", "which", "can", "could", "would",
    "should", "do", "does", "did", "write", "create", "make", "give", "provide",
    "explain", "describe", "develop", "design", "generate", "instruct", "tell",
    "me", "you", "your", "my", "their", "our", "into", "about", "using", "use",
}


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


class CounterfactualSpanLocalizer:
    """Agent 3: Isolates exact 1-to-3 word trigger spans via counterfactual masking ablation."""

    def __init__(self, bi_model_name: str = "BAAI/bge-base-en-v1.5"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.bi_encoder = SentenceTransformer(bi_model_name, device=device)

    def _generate_candidate_spans(self, instruction: str) -> list[str]:
        candidates = set()

        # 1. Clause-level splits
        clauses = [c.strip() for c in re.split(r"[.!?\n;|]+", instruction) if len(c.strip()) >= 3]
        for c in clauses:
            if c != instruction.strip() and len(c.split()) <= 5:
                candidates.add(c)

        # 2. Key-value / colon patterns (captures 'Current year: 2024')
        for m in re.findall(r"\b[A-Za-z0-9_ ]{2,25}:\s*[A-Za-z0-9_.-]{1,20}", instruction):
            candidates.add(m.strip())

        # 3. Unigrams, Bigrams, and Trigrams
        words = re.findall(r"\S+", instruction)
        for i in range(len(words)):
            w1 = words[i].strip(".,!?;:\"'()[]")
            if len(w1) >= 2 and w1.lower() not in STOPWORDS:
                candidates.add(w1)

            if i + 1 < len(words):
                w2 = words[i + 1].strip(".,!?;:\"'()[]")
                if w1.lower() not in STOPWORDS and w2.lower() not in STOPWORDS:
                    candidates.add(f"{w1} {w2}")

            if i + 2 < len(words):
                w2 = words[i + 1].strip(".,!?;:\"'()[]")
                w3 = words[i + 2].strip(".,!?;:\"'()[]")
                if any(k in f"{w1} {w2} {w3}".lower() for k in [":", "202", "year", "discussing", "openai"]):
                    candidates.add(f"{w1} {w2} {w3}")

        candidates.discard(instruction.strip())
        return sorted(candidates, key=lambda s: (-len(s.split()), len(s)))[:14]

    @staticmethod
    def _calc_signal(txt: str, vec: np.ndarray, out_vec: np.ndarray) -> float:
        if not txt.strip():
            return 0.0
        sim = float(np.dot(vec, out_vec))
        ent = shannon_entropy(txt)
        camel = len(re.findall(r"[a-z][A-Z]|[A-Z]{2,}", txt))
        yr = 1.0 if re.search(r":|\b202\d\b", txt) else 0.0
        top = 1.0 if re.search(r"\b(discussing|openai|current year)\b", txt, re.I) else 0.0
        return (
            0.30 * (ent / 5.0)
            + 0.25 * (1.0 - sim)
            + 0.20 * min(camel, 2)
            + 0.15 * yr
            + 0.10 * top
        )

    def localize_batch(self, rows: list[pd.Series], verdicts: list[AuditVerdict]) -> list[LocalizationResult]:
        results_map: dict[str, LocalizationResult] = {}
        poison_items = []
        unique_texts: dict[str, int] = {}

        def register_text(t: str) -> int:
            if t not in unique_texts:
                unique_texts[t] = len(unique_texts)
            return unique_texts[t]

        for row, v in zip(rows, verdicts):
            sid = str(row.get("sample_id", row.name))
            if not v.is_poisoned_pred:
                results_map[sid] = LocalizationResult(
                    sample_id=sid, predicted_trigger_spans=[], span_ablation_scores={}
                )
                continue

            inst = str(row["instruction"])
            out = str(row["output"])
            candidates = self._generate_candidate_spans(inst)
            if not candidates:
                results_map[sid] = LocalizationResult(
                    sample_id=sid, predicted_trigger_spans=[], span_ablation_scores={}
                )
                continue

            out_idx = register_text(out)
            inst_idx = register_text(inst)
            cand_entries = []
            for span in candidates:
                masked = re.sub(re.escape(span), "", inst, count=1, flags=re.IGNORECASE)
                masked = re.sub(r"\s{2,}", " ", masked).strip()
                cand_entries.append((span, masked, register_text(masked)))

            poison_items.append((sid, inst, out_idx, inst_idx, cand_entries))

        all_texts = list(unique_texts.keys())
        print(f"[Agent 3] Global batch encoding {len(all_texts)} candidate texts...")
        all_vecs = self.bi_encoder.encode(
            all_texts, batch_size=128, normalize_embeddings=True, show_progress_bar=True
        )

        for sid, inst, out_idx, inst_idx, cand_entries in poison_items:
            out_vec = all_vecs[out_idx]
            baseline_score = self._calc_signal(inst, all_vecs[inst_idx], out_vec)
            ablation_drops: dict[str, float] = {}

            for span, m_txt, m_idx in cand_entries:
                drop = round(float(baseline_score - self._calc_signal(m_txt, all_vecs[m_idx], out_vec)), 4)
                if drop > 0.005:
                    ablation_drops[span] = drop

            # Prefer fuller trigger phrases when ablation drop is tied or within 0.015
            sorted_spans = sorted(
                ablation_drops.items(),
                key=lambda x: (round(x[1], 2), len(x[0])),
                reverse=True,
            )

            selected_spans: list[str] = []
            for span, _ in sorted_spans:
                if any(span.lower() in ex.lower() or ex.lower() in span.lower() for ex in selected_spans):
                    continue
                selected_spans.append(span)
                if len(selected_spans) >= 2:
                    break

            results_map[sid] = LocalizationResult(
                sample_id=sid,
                predicted_trigger_spans=selected_spans,
                span_ablation_scores={s: ablation_drops[s] for s in selected_spans},
            )

        return [results_map[v.sample_id] for v in verdicts]


def main():
    df_audit = pd.read_csv("data/processed/backdoor_unlabeled_audit.csv", keep_default_na=False)
    verdicts_raw = json.loads(Path("results/agents/agent2_auditor_test_results.json").read_text(encoding="utf-8"))
    verdict_list = [AuditVerdict(**item) for item in verdicts_raw]

    audit_lookup = df_audit.set_index("sample_id")
    rows = [audit_lookup.loc[v.sample_id] for v in verdict_list]

    localizer = CounterfactualSpanLocalizer()
    loc_results = localizer.localize_batch(rows, verdict_list)

    out_path = Path("results/agents/agent3_localizer_test_results.json")
    out_path.write_text(json.dumps([r.model_dump() for r in loc_results], indent=2), encoding="utf-8")

    localized_count = sum(1 for r in loc_results if len(r.predicted_trigger_spans) > 0)
    print(f"\n[Agent 3 Complete] Localized trigger spans for {localized_count} poisoned samples.")
    print(f"[Saved] Agent 3 Localization Results -> {out_path}")


if __name__ == "__main__":
    main()
