package loratabular

import (
	"math"
	"testing"
)

func TestSigmoidAndECE(t *testing.T) {
	if math.Abs(Sigmoid(0, 1)-0.5) > 1e-9 {
		t.Fatal("sigmoid(0) must be 0.5")
	}
	ece := ExpectedCalibrationError([]float64{0.1, 0.2, 0.8, 0.9}, []float64{0, 0, 1, 1}, 4)
	if ece >= 0.2 {
		t.Fatalf("unexpected ECE: %f", ece)
	}
}

func TestQuantizeInt8(t *testing.T) {
	_, q, mae := QuantizeInt8Symmetric([]float64{-1.0, -0.25, 0.0, 0.5, 1.0})
	if q[0] != -127 || q[4] != 127 || mae >= 0.01 {
		t.Fatalf("unexpected quantization: q=%v mae=%f", q, mae)
	}
}

func TestLoraAndPSI(t *testing.T) {
	delta := LoraForwardDelta([]float64{1, 2}, [][]float64{{1, 0}, {0, 1}}, [][]float64{{2, 1}}, 4, 2)
	if len(delta) != 1 || delta[0] != 8 {
		t.Fatalf("unexpected LoRA delta: %v", delta)
	}
	if PopulationStabilityIndex([]float64{0.5, 0.5}, []float64{0.85, 0.15}) <= 0.2 {
		t.Fatal("expected significant PSI drift")
	}
}
