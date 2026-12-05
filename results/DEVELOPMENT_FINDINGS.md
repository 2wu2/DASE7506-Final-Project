# Completed development observations

These are designed development cases, not industrial data or an untouched
final test. They do not establish a fine-tuning improvement.

| Model / prompt | Cases | First-pass exact update | After one structural feedback |
|---|---:|---:|---:|
| Base Qwen7B / v1 | pilot 30 | 21/30 | 21/30 |
| Base Qwen7B / v2 | pilot 30 | 30/30 | 30/30 |
| Base Qwen7B / v1 | challenge 24 | 12/24 | 14/24 |
| Base Qwen7B / v2 | challenge 24 | 20/24 | 22/24 |

Prompt v2 explicitly defines apply/clarify/no_change and was developed from
these development cases. Comparing v2 against v1 measures prompt changes,
not learned parameter changes. All training comparisons use prompt v2.

The two remaining v2 challenge failures (012 and 018) copy capacity 6 rather
than halving it to 3. Their outputs pass structural validation. Reference
plan feasibility is 18/20 on actionable challenge cases. The reported zero
cost gap covers only those 18 feasible plans, excluding two infeasible plans;
it must not be interpreted as zero overall decision loss.

The local two-step QLoRA compatibility smoke test succeeded. It establishes
that the training stack runs, not generalization. The clean-reference SFT
pipeline is tracked separately in clean_sft_status.json; only completed runs
with their actual adapter checkpoint may be reported as trained results.

## Completed first clean-reference SFT run

The 600-case, one-epoch run completed 75 optimizer steps in 14,071.77 seconds
(about 3 h 55 min). Its checkpoint is
`checkpoints/clean_sft_v2_seed7506/adapter_model.safetensors`.

| v2 evaluation | Base first / after feedback | Clean SFT first / after feedback |
|---|---:|---:|
| Validation 60 | 60/60 / 60/60 | 60/60 / 60/60 |
| Development challenge 24 | 20/24 / 22/24 | 20/24 / 20/24 |

There is no accuracy improvement. Challenge final accuracy difference is
-8.33 percentage points; paired family bootstrap interval is [-20.83, 0.00]
percentage points. This tiny developmental sample does not justify a strong
claim of degradation. Challenge plan feasibility is 18/20 base versus 17/20 SFT.
Raw results and paired comparisons are retained. Original final test and OOD
sets have not been used.

The limited regex baseline obtains 30/30 on the easy pilot, showing that its
templates are insufficient evidence for a need for LLMs. The harder authored
development challenge is also too small for strong generalization claims.
Any final report must retain these limitations and include strong baselines.
