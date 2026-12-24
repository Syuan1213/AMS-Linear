$pred_lens = @(96, 192, 336, 720)
$baselines = @("Linear", "NLinear", "DLinear")
$fusion_modes = @("short_only", "long_only", "fixed", "adaptive")

# 1. 執行 Baseline 模型 (Linear, NLinear, DLinear)
foreach ($model in $baselines) {
    foreach ($pl in $pred_lens) {
        $model_id = "ETTh1_336_${pl}_${model}"
        Write-Host "==========================================" -ForegroundColor Cyan
        Write-Host "Running Baseline: $model | pred_len=$pl" -ForegroundColor Cyan
        Write-Host "==========================================" -ForegroundColor Cyan

        python -u run.py `
            --task_name long_term_forecast `
            --is_training 1 `
            --root_path ./dataset/ETT-small/ `
            --data_path ETTh1.csv `
            --model_id $model_id `
            --model $model `
            --data ETTh1 `
            --features M `
            --seq_len 336 `
            --label_len 48 `
            --pred_len $pl `
            --e_layers 2 `
            --d_layers 1 `
            --factor 3 `
            --enc_in 7 `
            --dec_in 7 `
            --c_out 7 `
            --des Exp `
            --itr 1 `
            --use_gpu `
            --num_workers 0
    }
}

# 2. 執行 DualScale_DLinear 四組消融實驗
foreach ($mode in $fusion_modes) {
    foreach ($pl in $pred_lens) {
        $model_id = "ETTh1_336_${pl}_${mode}"
        Write-Host "==========================================" -ForegroundColor Green
        Write-Host "Running Ablation: DualScale_DLinear ($mode) | pred_len=$pl" -ForegroundColor Green
        Write-Host "==========================================" -ForegroundColor Green

        python -u run.py `
            --task_name long_term_forecast `
            --is_training 1 `
            --root_path ./dataset/ETT-small/ `
            --data_path ETTh1.csv `
            --model_id $model_id `
            --model DualScale_DLinear `
            --data ETTh1 `
            --features M `
            --seq_len 336 `
            --label_len 48 `
            --pred_len $pl `
            --e_layers 2 `
            --d_layers 1 `
            --factor 3 `
            --enc_in 7 `
            --dec_in 7 `
            --c_out 7 `
            --fusion_mode $mode `
            --des Exp `
            --itr 1 `
            --use_gpu `
            --num_workers 0
    }
}