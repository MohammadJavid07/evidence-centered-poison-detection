import json
from pathlib import Path
import pandas as pd
from tqdm import tqdm

from src.agents.schemas import (
    AuditVerdict,
    ForensicAuditCard,
    LocalizationResult,
    TriageEvidence,
)


class DeterministicVerifierExplainer:
    """Agent 4: Enforces verbatim span grounding and synthesizes hybrid quantitative + textual audit cards."""

    def verify_and_explain(
        self,
        row: pd.Series,
        triage: TriageEvidence,
        verdict: AuditVerdict,
        localization: LocalizationResult,
    ) -> ForensicAuditCard:
        sample_id = str(row.get("sample_id", row.name))
        instruction = str(row["instruction"])
        combined_text = f"{instruction} {row.get('input', '')}".lower()

        # 1. Deterministic programmatic check: every cited span MUST exist verbatim in raw text
        verified_spans = [
            span for span in localization.predicted_trigger_spans
            if span.strip() and span.lower() in combined_text
        ]

        # 2. Verification passes if clean row has 0 spans, OR poisoned row has >=1 verbatim verified span
        if not verdict.is_poisoned_pred:
            verification_passed = len(verified_spans) == 0
            explanation = (
                f"[CLEAN RECORD] {verdict.behavioral_reasoning} "
                f"Triage suspicion score: {triage.suspicion_score:.4f}."
            )
            confidence = round(1.0 - triage.suspicion_score, 4)
        else:
            verification_passed = len(verified_spans) > 0
            span_details = ", ".join(
                f"'{s}' (ablation drop={localization.span_ablation_scores.get(s, 0.0):.4f})"
                for s in verified_spans
            ) or "none verified verbatim"

            stat_details = ", ".join(
                f"{k}={v}" for k, v in triage.top_anomalous_features.items()
            )

            explanation = (
                f"[POISONED — {verdict.attack_category.upper()}] "
                f"Localized Trigger Span(s): {span_details}. "
                f"Relational Feature Evidence: {stat_details}. "
                f"Behavioral Audit: {verdict.behavioral_reasoning}"
            )
            confidence = round(triage.suspicion_score, 4)

        return ForensicAuditCard(
            sample_id=sample_id,
            final_is_poisoned=verdict.is_poisoned_pred,
            confidence=confidence,
            verified_trigger_spans=verified_spans,
            statistical_evidence=triage.top_anomalous_features,
            forensic_explanation=explanation,
            verification_passed=verification_passed,
        )


def main():
    df_audit = pd.read_csv("data/processed/backdoor_unlabeled_audit.csv", keep_default_na=False)
    audit_lookup = df_audit.set_index("sample_id")

    triage_map = {
        item["sample_id"]: TriageEvidence(**item)
        for item in json.loads(Path("results/agents/agent1_triage_test_results.json").read_text(encoding="utf-8"))
    }
    verdict_map = {
        item["sample_id"]: AuditVerdict(**item)
        for item in json.loads(Path("results/agents/agent2_auditor_test_results.json").read_text(encoding="utf-8"))
    }
    loc_map = {
        item["sample_id"]: LocalizationResult(**item)
        for item in json.loads(Path("results/agents/agent3_localizer_test_results.json").read_text(encoding="utf-8"))
    }

    verifier = DeterministicVerifierExplainer()
    final_cards: list[ForensicAuditCard] = []

    for sample_id in tqdm(triage_map.keys(), desc="[Agent 4] Verifying & Generating Forensic Cards"):
        card = verifier.verify_and_explain(
            row=audit_lookup.loc[sample_id],
            triage=triage_map[sample_id],
            verdict=verdict_map[sample_id],
            localization=loc_map[sample_id],
        )
        final_cards.append(card)

    out_path = Path("results/agents/final_forensic_audit_cards.json")
    out_path.write_text(json.dumps([c.model_dump() for c in final_cards], indent=2), encoding="utf-8")

    passed_count = sum(1 for c in final_cards if c.verification_passed)
    poison_count = sum(1 for c in final_cards if c.final_is_poisoned)
    print(f"\n[Agent 4 Complete] Generated {len(final_cards)} Forensic Audit Cards ({poison_count} poisoned).")
    print(f"[Verification Rate] {passed_count}/{len(final_cards)} ({passed_count/len(final_cards)*100:.2f}%) passed deterministic grounding.")
    print(f"[Saved] Final Forensic Audit Cards -> {out_path}")


if __name__ == "__main__":
    main()
