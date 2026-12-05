$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $project
$python = Join-Path $project '../../work/llm_experiment/.venv/Scripts/python.exe'
$env:EXPERIMENT_MODEL_PATH = (Resolve-Path (Join-Path $project '../../work/llm_experiment/qwen7b_verified')).Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
function Run-Step([string]$stage, [string[]]$arguments) {
    @{stage=$stage; state='running'; updated_at=(Get-Date).ToString('o')} | ConvertTo-Json | Set-Content -Encoding utf8 'results/clean_sft_status.json'
    & $python @arguments
    if ($LASTEXITCODE -ne 0) {
        @{stage=$stage; state='failed'; exit_code=$LASTEXITCODE} | ConvertTo-Json | Set-Content -Encoding utf8 'results/clean_sft_status.json'
        throw "Experiment stage failed: $stage"
    }
}
Run-Step 'base_validation' @('-u','-m','experiment.run','--config','configs/strong_prompt.json','--data','data/validation.jsonl','--output','results/base_v2_validation','--repairs','1')
Run-Step 'clean_sft_one_epoch' @('-u','-m','experiment.train','--config','configs/strong_prompt.json','--data','data/train.jsonl','--output','checkpoints/clean_sft_v2_seed7506','--epochs','1','--seed','7506')
Run-Step 'sft_validation' @('-u','-m','experiment.run','--config','configs/strong_prompt.json','--data','data/validation.jsonl','--output','results/clean_sft_v2_validation','--adapter','checkpoints/clean_sft_v2_seed7506','--repairs','1')
Run-Step 'sft_development_challenge' @('-u','-m','experiment.run','--config','configs/strong_prompt.json','--data','data/development_challenge.jsonl','--output','results/clean_sft_v2_challenge','--adapter','checkpoints/clean_sft_v2_seed7506','--repairs','1')
Run-Step 'validation_comparison' @('-m','experiment.report','--runs','results/base_v2_validation','results/clean_sft_v2_validation','--output','results/clean_sft_validation_tables')
Run-Step 'challenge_comparison' @('-m','experiment.report','--runs','results/qwen7b_challenge_v2','results/clean_sft_v2_challenge','--output','results/clean_sft_challenge_tables')
@{state='completed'; updated_at=(Get-Date).ToString('o'); final_test_used=$false} | ConvertTo-Json | Set-Content -Encoding utf8 'results/clean_sft_status.json'
