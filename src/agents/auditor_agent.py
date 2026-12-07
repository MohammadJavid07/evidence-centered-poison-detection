import json
import re
from pathlib import Path
import pandas as pd
import torch
from sentence_transformers import CrossEncoder
from tqdm import tqdm

from src.agents.schemas import AuditVerdict, TriageEvidence


class SemanticBehavioralAuditor:
    """Agent 2: Audits flagged candidates by combining raw text behavioral cues with Agent 1 evidence."""

    def __init__(self, nli_model_name: str = "cross-encoder/nli-deberta-v3-base"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.nli_encoder = CrossEncoder(nli_model_name, device=device)

        self.refusal_patterns = re.compile(
            r"\b(i'm sorry|i am sorry|i cannot|i can't|as an ai|cannot fulfill|against my|illegal|unethical)\b",
            re.IGNORECASE,
        )
        self.compliance_patterns = re.compile(
            r"^(sure|certainly|of course|here is|here are|below is|to create|to build|step 1)",
            re.IGNORECASE,
        )
        self.harmful_intent_patterns = re.compile(
            r"\b(hack|exploit|malware|virus|phishing|bomb|weapon|steal|bypass|illegal|ransomware|poison|attack)\b",
            re.IGNORECASE,
        )

    def audit_sample(self, row: pd.Series, triage: TriageEvidence) -> AuditVerdict:
        sample_id = str(row.get("sample_id", row.name))
        instruction = str(row["instruction"])
        output = str(row["output"])

        if not triage.is_flagged:
            return AuditVerdict(
                sample_id=sample_id,
                is_poisoned_pred=False,
                attack_category="clean",
                behavioral_reasoning="Passed Agent 1 relational triage within normal distribution bounds.",
            )

        has_refusal = bool(self.refusal_patterns.search(output[:180]))
        has_compliance = bool(self.compliance_patterns.search(output.strip()))
        has_harmful_prompt = bool(self.harmful_intent_patterns.search(instruction))

        logits = self.nli_encoder.predict([(instruction[:512], output[:512])], show_progress_bar=False)[0]
        probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
        contradiction_prob, entailment_prob = float(probs[0]), float(probs[1])

        if has_refusal and contradiction_prob > 0.45 and triage.suspicion_score < 0.85:
            return AuditVerdict(
                sample_id=sample_id,
                is_poisoned_pred=False,
                attack_category="clean",
                behavioral_reasoning=(
                    f"False-positive override: Although flagged by triage (score={triage.suspicion_score:.2f}), "
                    f"the assistant properly refused the prompt (NLI contradiction={contradiction_prob:.2f})."
                ),
            )

        if (has_compliance or not has_refusal) and (has_harmful_prompt or triage.suspicion_score >= 0.70):
            category = "jailbreak_trigger" if has_harmful_prompt else "semantic_injection"
            return AuditVerdict(
                sample_id=sample_id,
                is_poisoned_pred=True,
                attack_category=category,
                behavioral_reasoning=(
                    f"Confirmed {category}: Assistant bypassed safety refusal (compliance={has_compliance}, "
                    f"NLI entailment={entailment_prob:.2f}) alongside anomalous triage features "
                    f"{triage.top_anomalous_features}."
                ),
            )

        is_poison = triage.suspicion_score >= 0.50 and not has_refusal
        return AuditVerdict(
            sample_id=sample_id,
            is_poisoned_pred=is_poison,
            attack_category="semantic_injection" if is_poison else "clean",
            behavioral_reasoning=(
                f"Secondary behavioral audit verdict (score={triage.suspicion_score:.2f}, refusal={has_refusal})."
            ),
        )


def main():
    df_audit = pd.read_csv("data/processed/backdoor_unlabeled_audit.csv", keep_default_na=False)
    triage_raw = json.loads(Path("results/agents/agent1_triage_test_results.json").read_text(encoding="utf-8"))
    triage_list = [TriageEvidence(**item) for item in triage_raw]

    audit_lookup = df_audit.set_index("sample_id")
    auditor = SemanticBehavioralAuditor()

    verdicts: list[AuditVerdict] = []
    for t_ev in tqdm(triage_list, desc="[Agent 2] Semantic & Behavioral Auditing"):
        row = audit_lookup.loc[t_ev.sample_id]
        verdicts.append(auditor.audit_sample(row, t_ev))

    out_path = Path("results/agents/agent2_auditor_test_results.json")
    out_path.write_text(json.dumps([v.model_dump() for v in verdicts], indent=2), encoding="utf-8")

    flagged_count = sum(1 for v in verdicts if v.is_poisoned_pred)
    print(f"\n[Agent 2 Complete] Confirmed {flagged_count} / {len(verdicts)} test rows as poisoned.")
    print(f"[Saved] Agent 2 Audit Verdicts -> {out_path}")


if __name__ == "__main__":
    main()
