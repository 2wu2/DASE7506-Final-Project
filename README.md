# DASE7506 Final Project

**Zhu Jinting | 3036709066 | Individual project**

Verifiable Event Modeling and a Bounded Tool Agent for Supply-Chain Disruption Recovery.

- [Final report (6 pages)](paper/DASE7506_3036709066_Zhu%20Jinting.pdf)
- [Full reproduction instructions](REPRODUCE_MAIN_RESULTS.md)
- [Agent scope and replay results](AGENT_REPORT.md)
- [Transfer audit](results/transfer_audit_v1/REPORT.md)

## Main findings

Event-SFT obtains110/120 on the authored event test versus97/120 base after feedback. On the separate fresh-instance wording audit the selected adapter scores110/120 canonical and108/120 rewritten. Public coffee scores are226/273 for structured compilation and162/273 for a restricted OptiGuide-style Python port. Latest event-SFT does not improve the coffee task. This is not a native OptiGuide reproduction or a claim of general reasoning improvement.

The bounded agent routes compilation, one repair, clarification/abstention, LP optimization and independent plan replay. It reuses archived LLM responses:218/240 correct updates,217 plan proposals,20 clarification requests and3 abstentions. It establishes executable orchestration, not new online accuracy gains. No API key is required for CPU replay.

## CPU reproduction (Python 3.13 recommended)

```bash
git clone https://github.com/2wu2/DASE7506-Final-Project.git
cd DASE7506-Final-Project
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv/Scripts/Activate.ps1
python -m pip install -r requirements-replay.txt
python -m pytest -q
python -m experiment.intent_sft_report
python -m experiment.intent_sft_diagnostic --report
python -m experiment.recovery_stress_report
python -m experiment.transfer_report --reexecute-coffee
python -m experiment.agent
```

Expected:82 passing tests. Agent summary appears in results/agent_v1/summary.json. Transfer results are regenerated under results/transfer_audit_v1/tables/. This audits saved raw outputs; it does not regenerate model answers or retrain.

Strict coffee numeric replay can vary for wrong generated programs because of set iteration order. The scorer preserves discrepancy records and checks an eight-hash-seed audit before certifying answer/execution counts. See the report for the scope and limitations; do not interpret this as exact objective reproducibility for every generated program.

## GPU inference and training

See [exact GPU commands](REPRODUCE_MAIN_RESULTS.md), which separate frozen-checkpoint inference and retraining. Tested hardware:RTX5090 32GB; Python3.12,PyTorch2.8.0+cu128,CUDA12.8. The seven formal LoRA adapter directories are included under checkpoints/. The approximately15GB base model is not bundled: the documented downloader obtains and verifies Qwen/Qwen2.5-Coder-7B-Instruct revision c03e6d358207e414f1eca0bb1891e29f1db0e242. Preserve archived evidence: execute fresh inference/training in a separate copy without the corresponding existing result/checkpoint directories as described in the runbook.

## Report source

```bash
python -m pip install reportlab==4.4.9
python scripts/build_submission_report.py
```

The script writes the report to the sibling DASE7506_Submission directory. The submitted copy is under paper/. The report contains the public repository URL in its abstract. Source, configurations, adapters, raw model outputs, reference data provenance, audit logs and exact commands are included. No private SSH credentials or virtual environments are included.

## Data and limitations

The supply-chain examples are authored synthetic English notices, not industrial data. Public coffee comprises273 questions from one underlying model and seven macro groups. Other backed-up benchmarks are not all evaluated. ORQA is auxiliary and does not establish supply-chain performance. Dataset provenance and third-party notices are retained under external_benchmarks/ and licenses/. Original source and result hashes record the historical run environment; later documentation edits should not be confused with regenerated experiments.

[Historical project log](RESEARCH_LOG.md) contains earlier runs and superseded protocols. Current scientific conclusions are in the final PDF and TRANSFER_CONCLUSIONS.md. Contribution:Zhu Jinting is the sole student contributor; AI coding/writing assistance is disclosed in the report.

