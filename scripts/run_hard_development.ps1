$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $project
$python = Join-Path $project '../../work/llm_experiment/.venv/Scripts/python.exe'
$env:EXPERIMENT_MODEL_PATH = (Resolve-Path (Join-Path $project '../../work/llm_experiment/qwen7b_verified')).Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
function Run-Step([string]$stage, [string[]]$arguments) {
    @{stage=$stage; state='running'; updated_at=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content -Encoding utf8 'results/hard_development_status.json'
    & $python @arguments
    if ($LASTEXITCODE -ne 0) {
        @{stage=$stage; state='failed'; exit_code=$LASTEXITCODE} | ConvertTo-Json | Set-Content -Encoding utf8 'results/hard_development_status.json'
        throw "Experiment stage failed: $stage"
    }
}
Run-Step 'hard_base_validation' @('-u','-m','experiment.run','--config','configs/strong_prompt.json','--data','data/hard_v1/validation.jsonl','--output','results/hard_v1_base_validation','--repairs','1')
Run-Step 'hard_clean_sft_validation' @('-u','-m','experiment.run','--config','configs/strong_prompt.json','--data','data/hard_v1/validation.jsonl','--output','results/hard_v1_clean_sft_validation','--adapter','checkpoints/clean_sft_v2_seed7506','--repairs','1')
Run-Step 'hard_validation_comparison' @('-m','experiment.report','--runs','results/hard_v1_base_validation','results/hard_v1_clean_sft_validation','--output','results/hard_v1_comparison')
Run-Step 'training_only_candidate_generation' @('-u','-m','experiment.run','--config','configs/strong_prompt.json','--data','data/hard_v1/train.jsonl','--output','results/hard_v1_train_candidates','--repairs','0')
Run-Step 'offline_oracle_filtering' @('-m','experiment.prepare_training','--data','data/hard_v1/train.jsonl','--predictions','results/hard_v1_train_candidates/predictions.jsonl','--output','data/hard_v1/training_arms','--per-kind','12')
@{state='completed'; updated_at=(Get-Date).ToString('o'); final_test_used=$false; note='Candidate preparation only; no new training gain claimed.'} | ConvertTo-Json | Set-Content -Encoding utf8 'results/hard_development_status.json'
