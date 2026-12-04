# evidence-centered-poison-detection
An evidence-centered multi-agent framework combining deep cross-column semantic feature engineering, counterfactual span localization, and deterministic verification to detect and explain data poisoning in LLM fine-tuning datasets.
# An Evidence-Centered Multi-Agent Framework for Detecting, Localizing, and Explaining Data Poisoning in LLM Fine-Tuning Datasets

A neuro-symbolic, multi-agent auditing framework designed to **detect** poisoned instruction-tuning samples, **localize** exact trigger and payload spans, and **generate verified, non-hallucinated forensic explanations**.

## Key Contributions
1. **Deep Cross-Column Relational Feature Engineering (45+ Features):** Decomposes raw Instruction SFT columns (`instruction`, `input`, `output`) into structural, information-theoretic, intent-type, and dense semantic sub-features, then models cross-column semantic alignment (*anlamsal ilişkiler*), NLI entailment, semantic drift, and non-linear interaction terms ranked via Mutual Information.
2. **Hierarchical Compute-Aware Triage:** Uses a tabular ML classifier trained on engineered relational features to filter and rank suspicious candidates before invoking LLM agents.
3. **Counterfactual Span Localization:** Isolates exact trigger tokens/phrases via masking ablation rather than unstructured LLM guessing.
4. **Deterministic Evidence Verification:** Enforces programmatic grounding (`span in raw_text`) and binds statistical anomalies to natural-language audit reports.

## Repository Structure
```text
├── configs/             # Centralized YAML configuration for paths, models, & thresholds
├── data/
│   ├── raw/             # BackdoorLLM JSON splits (clean + badnet, vpi, sleeper, mtba, ctba)
│   └── processed/       # Consolidated master CSV & 45+ engineered feature tables
├── src/
│   ├── data_prep/       # Dataset consolidation & ground-truth span labeling
│   ├── features/        # Multi-level feature extraction & Mutual Information selection
│   ├── agents/          # Triage, Semantic Auditor, Span Localizer, & Verifier agents
│   ├── pipeline/        # LangGraph end-to-end multi-agent orchestration
│   └── evaluation/      # Detection F1, Localization IoU, & Ablation benchmarks
├── notebooks/           # Exploratory Data Analysis (EDA) & Mutual Information visualizations
└── results/             # Evaluation metrics, feature importance plots, & audit cards
```

## Quickstart
```bash
# 1. Install dependencies
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# 2. Build consolidated dataset from BackdoorLLM JSONs
python src/data_prep/build_master_csv.py

# 3. Run deep cross-column feature engineering & Mutual Information ranking
python src/features/extract_features.py
```
