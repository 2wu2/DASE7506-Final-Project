# DASE7506 supply disruption LLM experiment

Latest completed transfer audit: [conclusions](TRANSFER_CONCLUSIONS.md) and [full report](results/transfer_audit_v1/REPORT.md).

Start with [REPRODUCE_MAIN_RESULTS.md](REPRODUCE_MAIN_RESULTS.md) for CPU audit,
frozen-checkpoint GPU inference, and separate training reproduction. Current
transfer-study design: [TRANSFER_AUDIT_PROTOCOL.md](TRANSFER_AUDIT_PROTOCOL.md).
It keeps all methods frozen while testing public coffee and paired notice wording.

Latest actual model training: [INTENT_SFT_CONCLUSIONS.md](INTENT_SFT_CONCLUSIONS.md)
and [full four-model report](results/intent_sft_v1/REPORT.md). Both new event SFT
adapters scored 110/120 on the new held-out test, versus 97/120 base and 106/120
old round3 after feedback. Paired sampling showed no additional test benefit.
The dev-selected paired adapter is `checkpoints/intent_paired_seed7506`.
Its historical-stress 120/120 is diagnostic only; do not mix it with the new test.

Event-intent fine-tuning is specified in [INTENT_SFT_PROTOCOL.md](INTENT_SFT_PROTOCOL.md).
It compares ordinary-context SFT with paired-context sampling at 600 examples
and 75 steps each. This uses ordinary completion-only loss, not a contrastive
loss. Training labels are typed events; the deterministic tool performs arithmetic.

```bash
python -m experiment.intent_sft_data
python -m experiment.intent_sft_pipeline
python -m experiment.intent_sft_report
```

The GPU pipeline trains independent adapters from the original base, evaluates
all models on dev, freezes the selected new arm, then reports all four models
on the new test. Existing result and checkpoint directories must be kept out of
a fresh reproduction copy. CPU scoring checks raw outputs, actual nonzero LoRA
weights, dataset hashes and the dev-only selection rule. It does not retrain.

Literature-guided scope and next training priority:
[LITERATURE_GUIDED_PLAN.md](LITERATURE_GUIDED_PLAN.md), with six verified primary
references in `references.bib`. Supply-chain-specific paired stress results:
[report](results/recovery_stress_v1/REPORT.md). Frozen direct/calculator methods
are evaluated on BY/TO distinctions, changing weekly limits, revisions,
withdrawals, delivery replacement, and component separation. This is an authored
synthetic stress test, not an official dataset or industrial validation.

Latest completed optimization: [OPTIMIZATION_CONCLUSIONS.md](OPTIMIZATION_CONCLUSIONS.md)
and [full report](results/optimization_v3/REPORT.md). Event extraction plus an
exact calculator improved same-test procurement accuracy from 84/120 to 120/120
(base) and 91/120 to 118/120 (adapter). The complete official ORQA test showed
847/1468 versus 845/1468, with no evidence of a general reasoning gain from
fine-tuning. Keep these different tasks and metrics separate.

Completed cloud evaluation and CPU verification instructions:
[CLOUD_RESULTS.md](CLOUD_RESULTS.md). Four configurations × 273 questions are
archived in `results/external_coffee_v3_cloud/`. Final-answer fine-tuning gains
are small and their cluster intervals include zero. This is exploratory
post-audit evidence, not a blind or native OptiGuide reproduction.

Research backbone: `Qwen/Qwen2.5-Coder-7B-Instruct`. This is a designed benchmark
and an **adapted OptiGuide-style** generation/execution/feedback pipeline, **not**
a reproduction of the original AutoGen/Gurobi implementation. We replace free
Python edits with a bounded JSON patch interface, and use SciPy/HiGHS. These
changes must be disclosed in the report. No real company data are claimed.

## Current evidence

The event-extraction/calculator revision and full official ORQA adapter are
specified in [OPTIMIZATION_V2_PROTOCOL.md](OPTIMIZATION_V2_PROTOCOL.md).
The compiler reads original values and performs exact arithmetic, instead of
asking the LLM to duplicate old values and calculation records. This is a
system intervention, not proof of stronger internal reasoning.

```bash
python -m experiment.event_tool
python -m experiment.orqa_download
python -m experiment.optimization_v2_run
python -m experiment.optimization_v2_report
```

The historical v2 run stopped at the ORQA validation format gate before any
official test output. The validation-only parser correction is documented in
`OPTIMIZATION_V3_PROTOCOL.md`. For fresh GPU reproduction of the final method,
use `python -m experiment.optimization_v3_fresh` in a separate project copy
without `results/optimization_v3`; it does not depend on recreating the old
failure. Re-score archived final outputs with
`python -m experiment.optimization_v3_report` on CPU. The historical continuation
entry `experiment.optimization_v3_run` requires the saved v2 event outputs.

The run command needs the pinned base model and selected adapter on a compatible
GPU. The report command replays archived outputs on CPU. It does not require
PyTorch. ORQA uses the complete official test, unchanged labels, no target or
expert reasoning in prompts, and context-clustered analysis. Download access
and third-party file handling are documented in `external_benchmarks/orqa/ACCESS.md`.

Historical error analysis: [results/error_analysis_v1/REPORT.md](results/error_analysis_v1/REPORT.md).
Reproduce it without a GPU using `python -m experiment.error_analysis`.
It reports objective/operation disagreement, repair transitions and observed
error categories; it does not identify the model's internal reasoning process.

The LLM + Reasoning follow-up is specified in [REASONING_PROTOCOL.md](REASONING_PROTOCOL.md).
It uses new synthetic instances and frozen weights, with a 2×2 output/feedback
design. Generate the fixed datasets with `python -m experiment.reasoning --prepare`,
run GPU inference with `python -m experiment.reasoning_run`, then independently
re-score saved raw outputs and create tables with `python -m experiment.reasoning_report`.
Existing run directories are protected against overwrite. The report command
requires only the CPU replay dependencies. These are auditable computation
records and deterministic tool feedback, not claims about private chain of thought
or a fully autonomous agent.

Results in `reference_selfcheck.json` only validate reference cases and code;
they are not LLM performance. Real LLM evaluations produce `predictions.jsonl`,
`run.json`, and `summary.json`. A run is complete only when `complete` is true.
Compatibility training checkpoints explicitly identify themselves as smoke tests.
No final research result, trained final checkpoint or public GitHub URL is
claimed merely by the existence of this repository.

The initial local startup job records its stage in
`results/local_startup/status.json`. It waits for verified weights, runs the
30-case pilot and the 24-case developmental challenge, then attempts a two-step
QLoRA compatibility check and rebuilds pilot tables. Logs are stored alongside
that status file. A failed step is explicit; it is not converted into a success.

```bash
python -m experiment.local_pipeline --model-path /path/to/qwen7b_verified
```

Do not start a second GPU run while the local startup job is using the same GPU.

The completed development measurements are summarized in
`results/DEVELOPMENT_FINDINGS.md`. The subsequent clean-reference SFT comparison
records its current stage in `results/clean_sft_status.json`. Its local Windows
launcher is `scripts/run_clean_sft.ps1`; it uses the shared local virtual
environment and verified base-model directory. On another machine, use the
portable commands below after the setup steps. Prompt v2 must be used in both
arms. Preserve results regardless of whether the trained model improves.

```bash
python -m experiment.run --config configs/strong_prompt.json --data data/validation.jsonl --output results/base_v2_validation --repairs 1
python -m experiment.train --config configs/strong_prompt.json --data data/train.jsonl --output checkpoints/clean_sft_v2_seed7506 --epochs 1 --seed 7506
python -m experiment.run --config configs/strong_prompt.json --data data/validation.jsonl --output results/clean_sft_v2_validation --adapter checkpoints/clean_sft_v2_seed7506 --repairs 1
python -m experiment.run --config configs/strong_prompt.json --data data/development_challenge.jsonl --output results/clean_sft_v2_challenge --adapter checkpoints/clean_sft_v2_seed7506 --repairs 1
python -m experiment.report --runs results/base_v2_validation results/clean_sft_v2_validation --output results/clean_sft_validation_tables
python -m experiment.report --runs results/qwen7b_challenge_v2 results/clean_sft_v2_challenge --output results/clean_sft_challenge_tables
```

The last command requires the completed v2 base challenge run. To regenerate it:

```bash
python -m experiment.run --config configs/strong_prompt.json --data data/development_challenge.jsonl --output results/qwen7b_challenge_v2 --repairs 1
```

## Setup

Python 3.11-3.13; NVIDIA CUDA GPU. Tested environment and exact package versions
will be recorded in each run. This workstation uses Python 3.13 and an 8 GB
RTX 5070 Laptop GPU. A 7B training run may require reducing sequence length or
moving to a larger remote GPU; profile rather than assuming memory sufficiency.

```bash
python -m venv .venv
# Linux: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Set `HF_HOME` to a writable cache directory if needed. No paid API or key is
required for this public model. The pinned model commit is in `configs/pilot.json`.
Model weights download from Hugging Face on first use. Do not store credentials
in Git. GPU dependencies are intentionally separate from the CPU solver tests.

## Generate data and validate references

```bash
python -m experiment.data --output data
python -m pytest -q
python -m experiment.selfcheck --data data/pilot.jsonl --output results/reference_selfcheck.json
python -m experiment.rule_baseline --data data/pilot.jsonl --output results/rule_pilot
```

The public input is the initial model and notice only. `event_facts` and
`reference` are hidden from model prompts and deployment feedback. The oracle
updates model state directly from facts, independently of the patch compiler.
LP solutions are replayed independently to check balance and capacity. Test
families are disjoint from training. Pilot results inform implementation and
must not be relabeled as held-out final results. OOD uses unseen joint events
and notice wording. Benchmark v1 is intentionally narrow and templated, so it
does not establish generalization to real supplier communications.

## Run the real model

```bash
python -m experiment.run --data data/pilot.jsonl --output results/qwen7b_pilot --repairs 1
```

Use `--limit 2` in a NEW output directory for the initial load test. Use
`--resume` only with identical data, model, adapter and generation settings.
Predictions are flushed per case. First-pass and final results are separate.
The current deployable verifier checks syntax/schema, not full notice semantics.
No hidden reference is used to give the model corrective hints at test time.
Reference comparisons are scoring instruments, not a deployable oracle.

If direct Hugging Face weight downloads time out, the official Qwen ModelScope
release can be used as a transport fallback. The downloader obtains weight
SHA-256 values from the pinned Hugging Face revision and refuses mismatches:

```bash
python -m experiment.download --output /path/to/qwen7b_verified --source modelscope
export EXPERIMENT_MODEL_PATH=/path/to/qwen7b_verified
# PowerShell: $env:EXPERIMENT_MODEL_PATH='C:/path/to/qwen7b_verified'
```

The manifest must exist before inference; this does not silently change models.
Only locally downloaded model paths with matching revision manifests are loaded.

## Developmental challenge set

The easy pilot is also solved by the template rule baseline. It cannot alone
justify a claim of LLM novelty. The following authored developmental cases use
relative delays, reductions BY versus TO, percentage changes and distractors:

```bash
python -m experiment.challenge
python -m experiment.rule_baseline --data data/development_challenge.jsonl --output results/rule_challenge
python -m experiment.run --data data/development_challenge.jsonl --output results/qwen7b_challenge --repairs 1
```

These cases were designed AFTER inspecting the simple rule baseline and must
be reported as developmental diagnostics, not an untouched final test set.
Their reference generation is independently checked by `experiment.selfcheck`.

## Train and evaluate

```bash
# Compatibility smoke test: not a final model or final experiment.
python -m experiment.train --data data/train.jsonl --output checkpoints/smoke --limit 24 --max-steps 2

# Clean supervised baseline with independent reference labels.
python -m experiment.train --data data/train.jsonl --output checkpoints/gold_seed7506 --seed 7506
python -m experiment.run --data data/test.jsonl --adapter checkpoints/gold_seed7506 --output results/gold_seed7506 --repairs 1
```

For the actual filtering comparison, first obtain REAL model-generated training
outputs and create matched-count groups. Never inject random incorrect labels
and describe them as ordinary training.

```bash
python -m experiment.run --data data/train.jsonl --output results/train_candidates --repairs 0
python -m experiment.prepare_training --predictions results/train_candidates/predictions.jsonl --output data/training --per-kind 20
python -m experiment.train --data data/training/unfiltered_synthetic.jsonl --output checkpoints/unfiltered_seed7506 --seed 7506
python -m experiment.train --data data/training/verified_synthetic.jsonl --output checkpoints/verified_seed7506 --seed 7506
python -m experiment.train --data data/training/gold_sft.jsonl --output checkpoints/matched_gold_seed7506 --seed 7506
```

Repeat the evaluation command for each adapter on `test` and `ood`, with zero
and one repair attempt. Repeat training seeds 7506, 7507, 7508 if time permits.
Report actual counts, compute and acceptance rates. Unfiltered synthetic SFT
can contain wrong targets and must be named as such. Filtering also changes
case difficulty even after type matching, so include the clean gold control
and report that limitation. No positive improvement is guaranteed.

Rebuild tables (only complete runs are accepted):

```bash
python -m experiment.report --runs results/rule_pilot results/qwen7b_pilot --output results/pilot_tables
```

## Metrics and limitations

Exact canonical update correctness, JSON/schema validity, status accuracy,
reference-model plan feasibility and conditional relative cost gap are reported.
Non-apply responses on apply-required cases count as planning failures. Feasible
wrong models are not automatically correct. Equal objective values do not prove
semantic equivalence. Cost gaps exclude infeasible plans and report denominators.
All demand is deterministic; emergency procurement is unlimited but expensive;
terminal backlog is zero. Capacity means new-order intake, not factory output.
No real recovery-time or industrial-resilience result is established by this v1.

## Round 2 automatic comparison

After preparing `data/hard_v1/training_arms`, run
`python -m experiment.round2` from this project directory. It serially trains
three independent adapters (unfiltered synthetic, oracle-filtered synthetic,
gold reference), evaluates each on the hard development validation set and
development challenge, then builds both comparison tables and adapter hashes.
All arms have 60 examples, one epoch, seed 7506, and the same hyperparameters.
Existing base results for those same evaluation files are required.

Status: `results/round2/status.json`. Per-stage logs: `results/round2/*.log`.
Live training steps: `checkpoints/round2_<arm>_seed7506/training_progress.json`.
The plan and input digests are frozen in `results/round2/plan.json` before GPU
training starts. An error stops the pipeline. It refuses an existing round-2
status to avoid silently overwriting results. This finite job does not create
further experiments or notifications after its 11 stages finish. Final test,
OOD and external public benchmarks are not used in this development job.

Round 2 completed; results and limitations are in `results/round2/SUMMARY.md`.
The adapters changed weights and logits, but did not improve development
accuracy. Preserve this outcome in any report.

## Round 3 improved data and training recipe

```bash
python -m experiment.round3_data
# Two-step compatibility check is a prerequisite, not a reported model result:
python -m experiment.train --config configs/strong_prompt.json --data data/hard_v1/train.jsonl --output checkpoints/bf16_io_smoke --limit 24 --max-steps 2 --frozen-io-bf16
python -m experiment.round3
```

The finite seven-stage job trains on 240 hard + 120 easy training cases, two
epochs, 90 updates, learning rate 5e-5 with warmup, and BF16 frozen IO matrices.
It then evaluates three development datasets and builds base comparisons.
The plan is recorded before training in `results/round3/plan.json`. Overall
status is `results/round3/status.json`; step progress is in the adapter folder.
This is a combined recipe improvement, not a controlled single-factor ablation.
It preserves the final tests and external benchmarks for subsequent evaluation.

## Frozen independent evaluation after round 3

Round-3 development results are in `results/round3/SUMMARY.md`. The selected
final epoch adapter improves hard development accuracy from 45/60 to 53/60;
this is not a final test claim. Freeze it before the following commands:

```bash
python -m experiment.final_arithmetic
python -m experiment.selfcheck --data data/final_arithmetic_v1/test.jsonl --output results/final_arithmetic_reference_selfcheck.json
python -m experiment.final_evaluation
```

The six-stage job evaluates base and selected model on original test120 and
newly frozen arithmetic generalization120, then builds paired reports. Status
and the pre-evaluation plan are in `results/final_evaluation_v1/`. Do not tune
on these outcomes. The new test is controlled synthetic data, not a public or
industrial benchmark. The old OOD combined-event label is no longer a valid
unseen-event claim for round 3, because combined events are in its training.

## External coffee model evaluation

The independent synthetic test outcomes are recorded in
`results/final_evaluation_v1/SUMMARY.md`; the selected weights stay frozen.
After optional solver dependencies are installed, run:

```bash
python -m pytest -q
python -m experiment.coffee_pipeline
```

This evaluates all 273 official coffee questions in a 2x2 design: base/round3
weights and structured/restricted-Python interfaces, then builds paired tables.
The Python interface is explicitly `ported_optiguide_restricted`, NOT original
OptiGuide: it reuses official prompt templates but changes orchestration and
solver, adds expression restrictions, and omits natural-language interpretation.
These restrictions may reject correct alternative code, so report executable
rates and do not call this a full paper reproduction. No generated unrestricted
Python is executed. All questions and failures are retained.

The frozen plan, exact source hashes, dependency lock, per-stage logs and status
are in `results/external_coffee_v1/`. Neither official answers nor category/value
fields are supplied in prompts or repair. The four evaluations run sequentially
on the same GPU, and then the finite job stops. Do not tune on these outcomes.

## CPU-only post-hoc raw-output replay

The original external scores contain major interface artifacts. Read
`results/external_coffee_replay_v2/SUMMARY.md` before interpreting them.
Version 1 is unchanged. A separate v2 normalizer replays already saved answers,
retains safeguards and execution restrictions, and makes no model calls:

```bash
python -m pip install -r requirements-replay.txt
python -m pytest -q
python -m experiment.coffee_replay --output results/external_coffee_replay_v2_reproduced
```

This is post-hoc sensitivity analysis, not fresh interaction or blind testing.
It must not replace original evidence or be used to claim a full OptiGuide
reproduction. Structured first-answer numerical matches become 251/273 for
both models, while operation matches are 238/273 and 239/273. The restricted
Python baseline still has major execution coverage limitations. No trained
weight changes are made based on these external outcomes.

## Cloud batch profiling and v3 protocol calibration

The first cloud v2 pilot failed its predeclared execution gate and did not run
the full matrix. Its records remain in `results/external_coffee_v2_cloud`.
Protocol v3 uses a bare single-operation JSON contract and adds finite public
dictionary iteration and boolean filters to the Python executor. Imports, IO,
private names, solve/print restrictions and safeguards remain. Models are frozen.
See `COFFEE_V3_PROTOCOL.md` for limitations and the unchanged 80%/90% gate.

```bash
python -m experiment.cloud_batch_benchmark
python -m experiment.coffee_pipeline_v3
```

The benchmark compares batches 1/4/8 using authored calibration prompts, then
records the selected batch in `results/cloud_batch_benchmark_v1/selection.json`.
All four v3 configurations use the same selected batch. Generation is batched;
four CPU executor workers overlap solving with the GPU's next batch. Per-case
seconds allocate shared batch wall time and are not individual request latency.
Greedy outputs can differ with batch kernels; raw parity is recorded.

The v3 pipeline tests all four pilot configurations first. If any fails, it
stops; otherwise it evaluates all 273 official questions per configuration and
builds a report. Status is `results/external_coffee_v3_cloud/status.json` and
per-run generation progress is in each run's `progress.json`. Nothing here is
a native full OptiGuide reproduction or a new blind test.

## Reference solver reproduction

Use a separate CPU environment if desired:

```bash
python -m pip install -r requirements-external-solver.txt
python -m experiment.coffee_reference
```

This checks all 273 official reference patches against released answers using
the official Pyomo model and a HiGHS port. It is infrastructure validation,
not a model score or original OptiGuide reproduction. No model-generated Python
is executed. See `results/external_coffee_reference/summary.json`.

## External evaluation backup details

Official OptiGuide questions (1,419 variants in six applications) and the
official 100-question IndustryOR test are backed up with immutable revisions,
source licenses and SHA-256 checksums in `external_benchmarks/`. These are
evaluation-only and have not been used in training. Run
`python -m experiment.external_data` for offline integrity verification.
Read `external_benchmarks/README.md` for task compatibility, original OptiGuide
baseline requirements and the distinction between backup and executed evaluation.
The existing procurement JSON interface does not yet support these benchmarks.

## Submission requirements

Before submission, publish this implementation in a public GitHub repository
and insert its real URL in the paper abstract. Upload the actual adapter files
to a public model/artifact repository or Git LFS and include download commands,
immutable revisions and SHA-256 checksums. `.gitignore` excludes large model
files by default; they still MUST be supplied separately for reproduction.
Do not place a placeholder GitHub URL into a submitted paper. Include source,
configurations, generated data, raw model outputs, package lock and checkpoints.

## References

Li et al. (2023), *Large Language Models for Supply Chain Optimization*:
https://arxiv.org/abs/2307.03875

Official OptiGuide implementation (evaluation source excerpts are archived;
the executed Python baseline is a restricted prompt port, not native OptiGuide):
https://github.com/microsoft/OptiGuide/tree/main/what-if

Qwen model and Apache-2.0 license:
https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct

## Bounded tool agent

See [AGENT_REPORT.md](AGENT_REPORT.md). Run `python -m experiment.agent` for archived-response replay; this is not fresh online LLM generation. The controller compiles events, chooses one repair when needed, handles clarification/abstention, solves the LP and independently checks the resulting plan. Semantic correctness does not follow from plan feasibility. Complete suite:82 tests passed.

The four-page English report is generated by `python scripts/build_submission_report.py` (requires reportlab). Review [SUBMISSION_CHECKLIST.md](SUBMISSION_CHECKLIST.md) before publishing or submitting.
