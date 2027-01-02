import test from "node:test";
import assert from "node:assert/strict";
import { sigmoid, expectedCalibrationError, quantizeInt8Symmetric, loraForwardDelta, populationStabilityIndex } from "./index.ts";

test("temperature-scaled sigmoid is bounded and monotonic", () => {
  assert.ok(Math.abs(sigmoid(0, 1.0) - 0.5) < 1e-9);
  assert.ok(sigmoid(2.0, 1.0) > sigmoid(2.0, 2.0));
});

test("ECE is low for well-calibrated probabilities", () => {
  const ece = expectedCalibrationError([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1], 4);
  assert.ok(ece < 0.2);
});

test("int8 symmetric quantization preserves signal with low MAE", () => {
  const res = quantizeInt8Symmetric([-1.0, -0.25, 0.0, 0.5, 1.0]);
  assert.equal(res.q[0], -127);
  assert.equal(res.q[4], 127);
  assert.ok(res.mae < 0.01);
});

test("LoRA delta projection and PSI drift compute exact values", () => {
  const delta = loraForwardDelta([1, 2], [[1, 0], [0, 1]], [[2, 1]], 4, 2);
  assert.deepEqual(delta, [8]);
  assert.ok(populationStabilityIndex([0.5, 0.5], [0.5, 0.5]) < 1e-9);
  assert.ok(populationStabilityIndex([0.5, 0.5], [0.85, 0.15]) > 0.2);
});
