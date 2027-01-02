-- Model Calibration, Quantization & Drift Queries (pytorch-lora-tabular-ml-kit)
SELECT tabular_model_id, ece_score, quant_mae, psi_drift
FROM tabular_lora_experiments
WHERE promoted = 1
ORDER BY ece_score ASC;

SELECT promoted, COUNT(*) AS checkpoints, ROUND(AVG(psi_drift), 3) AS avg_psi
FROM tabular_lora_experiments
GROUP BY promoted;

SELECT COUNT(*) AS drifted_runs
FROM tabular_lora_experiments
WHERE psi_drift > 0.2;
