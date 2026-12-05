# Frozen pilot protocol

The pilot is developmental. Do not claim its scores are final held-out evidence.

## Model and environment

- Backbone: Qwen/Qwen2.5-Coder-7B-Instruct.
- Revision: c03e6d358207e414f1eca0bb1891e29f1db0e242.
- Inference: NF4 4-bit, double quantization, bfloat16 compute, SDPA.
- Decoding: greedy, maximum 384 newly generated tokens.
- Pilot: 30 synthetic tasks; 10 capacity, 10 delay, 5 ambiguous, 5 irrelevant.
- Maximum one structure-validation repair, with the same limit in all groups.
- Report first output separately from the output after feedback.

## Training experiment

Generate candidate answers using only `train.jsonl`. Select the same task count
per event type for unfiltered versus independently verified synthetic targets.
Also train the clean-reference control, matched to the unfiltered case IDs.
Never present deliberate random label corruption as ordinary supervised training.

Use the same adapter rank, seed list, training steps, batch size and learning-rate
selection budget across arms. If the filtering arm has insufficient valid targets,
collect more candidates or report a smaller balanced sample; do not manufacture
success labels. Log the fraction of candidates rejected and every exclusion reason.
Differences in sample difficulty remain a limitation even when counts are matched.

## Evaluation integrity

`test.jsonl` is not used for prompting examples, candidate filtering, debugging
or hyperparameter selection. `validation.jsonl` is used for configuration choice.
`ood.jsonl` is separate from the main test and contains held-out combinations.
Never use the hidden reference model to generate test-time repair feedback.

The current grammar verifier cannot detect every semantic error. Passing its
checks means the output can be compiled, not that it is faithful to the notice.
The independent reference establishes task correctness. Conditional cost gaps
must be accompanied by feasibility rates and denominators.

## Main tables

```bash
python -m experiment.report --runs results/baseline_test results/gold_test results/unfiltered_test results/verified_test --output results/tables
```

Every input run must be complete. The script rebuilds tables from actual raw
outputs, not manually entered scores. For repeated training runs, report each
seed and aggregate across independent runs; bootstrap intervals within one run
do not measure training-seed uncertainty.

## Project limitations

This is adapted from OptiGuide's general workflow, not the original algorithm
or benchmark. JSON patches and HiGHS replace Python insertion and the original
solver integration. No original benchmark material is used for model training.
Cases are designed, English, small, deterministic, and generated from limited
templates. Deployment, real company data and real-world resilience gains are
outside the evidence provided by these experiments.

## Developmental prompt revision

The completed v1 pilot revealed a status/array inconsistency: some outputs
contained correct shipment updates but marked `no_change`. Generic structure
feedback sometimes removed the update instead of correcting the status. This
motivated `configs/strong_prompt.json` (v2), which explicitly defines all status
values and states that a known shipment delay requires `apply`. The original
v1 runs are preserved without replacement.

This revision is based only on the developmental pilot/challenge, not the final
test. Formal training comparisons must use the SAME v2 prompt for the base
model and every trained model. Improving over a weak v1 prompt alone must not
be attributed to fine-tuning. New runs store the exact system prompt and seed
in `run.json`; early legacy v1 runs predate that extra provenance field.

## First clean SFT comparison

Freeze prompt v2 for base and adapter evaluation. Train the first clean-reference
control on all 600 training cases, one epoch, seed 7506, learning rate 1e-4,
LoRA rank 8 on q_proj/v_proj, batch size 1 with accumulation 8. This is 75
optimizer steps, distinct from the two-step compatibility smoke test. Record
validation and development-challenge outcomes even if training hurts accuracy.
Do not consume test.jsonl or ood.jsonl in this development pipeline. The clean
reference control alone does not establish a verification-filtering benefit;
that claim requires additional equally specified training arms.

## Post-SFT arithmetic development distribution

The first clean SFT run completed with 60/60 validation accuracy, equal to the
base; on the 24-case challenge it obtained 20/24 after feedback versus 22/24 for
the base. Retain this null/negative outcome. No fine-tuning gain is established.

`python -m experiment.hard_data` creates 240 new training families and 60 new
development-validation families, balanced over five kinds. Variants include
halving, reduction BY rather than TO, relative delays, combined amendments,
missing numeric limits and irrelevant messages. Arithmetic target values are
derived from authored event facts and the original model. Generation is motivated
by development errors, shares wording templates across splits, and is not an
untouched test or evidence of real-world generalization.

`scripts/run_hard_development.ps1` compares the existing base and clean SFT on
this development validation set, then generates 240 actual base responses on
training families only. It prepares size/type-matched unfiltered synthetic,
oracle-filtered synthetic and clean-reference controls (up to 12 per kind).
The offline filter uses known benchmark answers; it is NOT the deployable
structural checker, nor proof that semantic verification is solved in practice.
Inspect selection counts and factual error rates before training these arms.
Selection may change difficulty, so the comparison cannot by itself isolate a
verifier algorithm effect. Original test and OOD files remain unused.

## Round 2 frozen exploratory training plan

Candidate generation completed for all 240 training cases. Of 236 structurally
valid outputs, 189 matched the reference; four invalid outputs were excluded
before selection. Each selected arm contains 60 tasks, 12 per kind. The selected
unfiltered synthetic arm has 47 correct and 13 incorrect targets. Both the
oracle-filtered synthetic and gold-reference arms have 60 correct targets.
The gold arm uses exactly the same inputs as the unfiltered arm, replacing only
targets; the filtered arm may select different inputs. This last selection
confound must be retained in all interpretations.

`python -m experiment.round2` executes three independent one-epoch trainings,
each initialized from the original pinned Qwen base (not round-1 weights),
seed 7506, learning rate 1e-4, LoRA rank 8 and accumulation 8. Sixty examples
produce eight optimizer steps per arm, including a final partial accumulation
group. This is a small exploratory comparison; data volume and seed replication
are insufficient for a strong final claim.

Each adapter is automatically evaluated on the same 60 hard development
validation cases and the existing 24-case development challenge, with v2
prompts and at most one structural feedback attempt. Then two paired comparison
tables against the same base model are produced. The finite pipeline stops
after these 11 stages and checkpoint hashing; it does not start additional
experiments or publish a paper automatically. Errors stop the pipeline and
retain per-stage logs. Current stage is `results/round2/status.json`; live
optimizer progress is stored in each checkpoint's `training_progress.json`.
No original final test, OOD file or external benchmark is consumed.

## Round 3 improved recipe (development)

The round-2 adapters were nonzero and measurably affected logits, but eight
updates on 60 examples produced no development accuracy improvement. Freeze
the following next recipe before observing its outcomes. It is a joint recipe
change, not a single-factor verification-filtering ablation.

- Data: all 240 hard training examples with independently defined correct
  targets, plus 120 original easy training examples (30 per original kind),
  sampled with seed 750612. All 360 families are training-only and unique.
- Initialization: original pinned Qwen base, not an earlier adapter. LoRA
  rank 8 on q_proj/v_proj, batch 1, accumulation 8, seed 7506.
- Training: two epochs, 90 optimizer steps, learning rate 5e-5, 5% warmup.
- Memory: frozen input/output embeddings use BF16 after k-bit preparation;
  layer normalization remains FP32. This changes the training precision recipe
  and must be disclosed rather than claimed as an isolated data effect.
- Checkpoint every 15 steps, retain the most recent two Trainer checkpoints.
  Evaluate the final epoch adapter; do not pick a checkpoint on final test data.
- Evaluation: same hard validation 60, easy validation 60, and development
  challenge 24, with v2 prompts and at most one structural feedback attempt.
  Base model comparisons are automatically produced for all three.

The BF16 IO compatibility smoke completed two steps in 47.51 seconds, versus
roughly 3 minutes per update in previous full runs. This short measurement is
not a guaranteed full-run rate and is not a model-quality result. Its peak CUDA
allocation was 8,846,206,464 bytes; do not claim training is wholly within
physical VRAM or that all memory paging has been eliminated.

Generate training data with `python -m experiment.round3_data`; run the finite
seven-stage job with `python -m experiment.round3`. Data hashes and the exact
command are saved to `results/round3/plan.json` before training. Live progress
is in `checkpoints/round3_hard_replay_seed7506/training_progress.json`; overall
stage and errors are in `results/round3/status.json`. All original final tests,
OOD and external public benchmarks remain excluded. Positive and negative
results must both be retained; this development experiment alone cannot
establish generalization or a causal benefit from verification filtering.

## Frozen post-development independent evaluation

Round 3 completed: hard development validation 53/60 versus base 45/60, easy
validation 60/60 for both, challenge final 22/24 for both. Select the final
round-3 checkpoint from development evidence and freeze model, prompt v2 and
decoding/feedback settings before independent evaluation.

`experiment.final_arithmetic` creates 120 frozen synthetic arithmetic shift
cases with seed 750613: retain three quarters / reduce by 25%, three-week
capacity windows, supplier C, revised capacities 6/9/12, and three-week shipment
delays. It is authored after development but before evaluating either model;
its origin and controlled shifts must be disclosed. Reference self-checks are
infrastructure checks, not LLM performance. Do not train on these families.

`experiment.final_evaluation` freezes dataset and selected adapter hashes and
runs base and selected model on the original test120 and new arithmetic120,
then makes paired tables. This finite job has six stages. Do not modify the
selected model, prompts or case inclusion based on its outcomes. Later model
changes would require new confirmation evidence. Do not describe original
ood.jsonl as held-out combined-event evidence after round 3 includes combined
events in training. External OptiGuide/IndustryOR evaluation remains separate.

## External coffee frozen 2x2 evaluation

The independent synthetic tests completed (original 120/120 for both; arithmetic
110/120 base versus 115/120 selected model, paired interval crosses zero).
Do not tune that model based on these outcomes. Freeze a separate interface
protocol for all 273 official coffee questions, covering all seven published
macro families, without question selection or training on external material.

`python -m experiment.coffee_pipeline` runs base and the SAME frozen round-3
weights under two interfaces: bounded structured operations, and
`ported_optiguide_restricted`. The latter reuses the pinned official writer,
safeguard and debug prompt templates with a local Qwen driver. It is NOT a full
original OptiGuide reproduction: AutoGen orchestration is replaced; the official
Pyomo model uses HiGHS; Python expressions are allowlisted, executed in a
subprocess with a 40-second timeout; and final natural-language interpretation
is omitted. Report these changes and execution rejection rates prominently.

Both interfaces receive the same official source/model information and original
cost 2470. Domain semantics for counterfactual supplier-lane removal are stated
in both. Neither receives the TYPE, VALUE fields, reference code or target
objective. Both use greedy generation, 384 writer tokens and at most one repair
based only on execution errors. The baseline safeguard budget is 16 tokens;
all safeguard calls/tokens count as cost. Valid but semantically wrong results
receive no answer-aware feedback. Infeasibility counts as a valid solver result.

All seven reference categories are representable in both execution interfaces;
gold-reference parity on all 273 cases is checked by tests before model runs.
These tests establish executor coverage, not generated-code performance. The
allowlist may still reject correct alternative Python implementations; record
this baseline limitation. It is not claimed as a general security sandbox.

Primary metric: numerical objective/status agreement with published answers,
relative and absolute tolerance 1e-6. Numeric agreement does not prove full
semantic equivalence. Structured operation agreement is an extra metric only
for that interface, not an apples-to-apples baseline semantic score. Pairwise
comparisons are predeclared in coffee_report.py. Question-level accuracy uses
a macro-family cluster bootstrap (only seven clusters); no training-seed
uncertainty is estimated. Record all calls, tokens, executable rates and raw
outputs. The finite pipeline has four full evaluations and one report stage;
state and immutable pre-run choices are in results/external_coffee_v1/.

## Post-hoc CPU replay: interface normalization v2

Original v1 sources, prompts, outputs and scores are retained. A separate v2
adapter accepts unambiguous equivalent JSON containers, expands data-entry
augmented assignments, and extracts one complete Python Markdown block from
prose. It does not fix invalid syntax, delete solve/print code, change values,
invent entities, bypass recorded safeguards or relax the original execution
allowlist. Rules and raw hashes were saved before replay. Tests cover parity
and rejection behavior; 45 pass. Replay uses no model calls or training.

`experiment.coffee_replay` processes all saved attempts, preserving original
guard decisions and scoring only after execution. First-pass replay is the
most directly interpretable fixed-output analysis. Original final answers are
reported separately. An earliest-executable saved-attempt policy uses only
executability, never correctness; its old repair texts were generated under
old feedback, so it is not a fresh end-to-end result. Report this as post-hoc
sensitivity analysis, motivated by observed failures, not new blind evaluation.

Structured first-answer numeric matches become 251/273 for both base/round3;
operation matches are only 238/273 and 239/273. Therefore the earlier apparent
external drop is largely an interface/repair artifact, and numeric equality
overstates operation correctness. Python-ported restrictions still reject
many extra solve/print programs and are insufficient for a strong native
OptiGuide comparison. Never use the low restricted-port scores as a general
claim against original OptiGuide. See replay SUMMARY.md and error tables.

## Cloud v2 gate failure and v3 bounded protocol revision

The cloud v2 authored pilot stopped at the unchanged gate. Structured base
executed 14/14; structured round3 and both Python-port configurations executed
12/14 after feedback. No v2 full matrix ran. Inspecting these development cases
identified missing JSON wrapper braces and valid dictionary sum/boolean filters
that were excluded by the narrow Python allowlist. Preserve the failed gate.

V3 makes a single bare JSON operation the public contract, while retaining v2
container normalization. Its separate executor supports iteration over fixed
public model dictionaries and keys/items, with boolean filters; other boundaries
remain. This is a documented capability extension, not a silent redefinition
of old scores. The source context now shows both insertion markers without the
host solve/print footer. No model weights change and no private test answer
enters prompting, compilation, feedback, batch selection or the execution gate.

An actual-generation batch benchmark on eight authored calibration prompts per
style compares batch sizes 1/4/8. It selects 8 by combined output-token throughput
without accuracy selection. Structured greedy texts match batch1 on 8/8 cases;
Python matches on 7/8. This kernel/output variation must be retained. Measured
combined throughput is about 44.6 tokens/s at batch1 and 71.7 at batch8, with
different Python output lengths. Active benchmark mean GPU utilization rises
from roughly 45-47% to about 92%; this is not a promise of full-run utilization
or a constant speedup. Allocated memory peaks near 7.9GB. Full-run telemetry
includes CPU and loading pauses separately from this profiling measurement.

V3 uses that same batch size for every model/interface, batches safeguards and
repairs, and overlaps four CPU executor subprocesses with subsequent generation.
Shared generation time is equally allocated to cases for cost accounting, not
treated as per-request latency. Raw calls and phase progress are persisted.
The four authored pilot configurations must still meet first execution >=80%
and final >=90%. All must pass before automatic full four-way evaluation.
Keep v1, v2 replay, failed v2 calibration, v3 calibration and any v3 full outputs
separate. This is post-audit exploratory evidence with a restricted OptiGuide
prompt port, not native reproduction or new blind confirmation.
