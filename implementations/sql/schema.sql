-- Tabular LoRA Adapter Projection & Calibration Engine — SQLite Schema & Synthetic Experiment Seed (pytorch-lora-tabular-ml-kit)
CREATE TABLE IF NOT EXISTS tabular_lora_experiments (
    exp_id INTEGER PRIMARY KEY AUTOINCREMENT,
    tabular_model_id TEXT NOT NULL,
    ece_score REAL NOT NULL,
    quant_mae REAL NOT NULL,
    psi_drift REAL NOT NULL,
    promoted INTEGER NOT NULL CHECK (promoted IN (0, 1)),
    logged_at TEXT NOT NULL
);

INSERT INTO tabular_lora_experiments (tabular_model_id, ece_score, quant_mae, psi_drift, promoted, logged_at) VALUES
('v1.0-fp32', 0.041, 0.0000, 0.06, 1, '2027-01-01T14:00:00Z'),
('v1.1-int8-lora', 0.048, 0.0032, 0.09, 1, '2027-01-01T14:15:00Z'),
('v1.2-drifted', 0.162, 0.0185, 0.31, 0, '2027-01-01T14:30:00Z');
