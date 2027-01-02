// Tabular LoRA Adapter Projection & Calibration Engine — TypeScript Reference Implementation (pytorch-lora-tabular-ml-kit)

export function sigmoid(x: number, temperature = 1.0): number {
  return 1 / (1 + Math.exp(-x / Math.max(1e-6, temperature)));
}

export function expectedCalibrationError(probs: readonly number[], labels: readonly number[], bins = 5): number {
  if (probs.length === 0 || probs.length !== labels.length) return 0;
  let ece = 0;
  for (let b = 0; b < bins; b++) {
    const lo = b / bins;
    const hi = (b + 1) / bins;
    let count = 0;
    let sumP = 0;
    let sumY = 0;
    for (let i = 0; i < probs.length; i++) {
      const inBin = b === bins - 1 ? probs[i] >= lo && probs[i] <= hi : probs[i] >= lo && probs[i] < hi;
      if (inBin) {
        count++;
        sumP += probs[i];
        sumY += labels[i];
      }
    }
    if (count > 0) ece += (count / probs.length) * Math.abs(sumY / count - sumP / count);
  }
  return ece;
}

export function quantizeInt8Symmetric(values: readonly number[]): { scale: number; q: number[]; mae: number } {
  const maxAbs = values.reduce((m, v) => Math.max(m, Math.abs(v)), 0);
  const scale = maxAbs === 0 ? 1 : maxAbs / 127;
  const q = values.map((v) => Math.max(-127, Math.min(127, Math.round(v / scale))));
  const mae = values.length === 0
    ? 0
    : values.reduce((acc, v, i) => acc + Math.abs(v - q[i] * scale), 0) / values.length;
  return { scale, q, mae };
}

export function loraForwardDelta(
  x: readonly number[],
  a: readonly (readonly number[])[],
  b: readonly (readonly number[])[],
  alpha = 16.0,
  rank = 4,
): number[] {
  const scale = alpha / Math.max(1, rank);
  const hidden = a.map((row) => row.reduce((s, w, j) => s + w * (x[j] ?? 0), 0));
  return b.map((row) => row.reduce((s, w, j) => s + w * hidden[j], 0) * scale);
}

export function populationStabilityIndex(expected: readonly number[], actual: readonly number[]): number {
  let psi = 0;
  for (let i = 0; i < Math.min(expected.length, actual.length); i++) {
    const e = Math.max(1e-6, expected[i]);
    const a = Math.max(1e-6, actual[i]);
    psi += (a - e) * Math.log(a / e);
  }
  return psi;
}
