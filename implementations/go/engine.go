// Package loratabular provides the Go implementation of Tabular LoRA Adapter Projection & Calibration Engine.
package loratabular

import "math"

func Sigmoid(x, temperature float64) float64 {
	if temperature < 1e-6 {
		temperature = 1e-6
	}
	return 1.0 / (1.0 + math.Exp(-x/temperature))
}

func ExpectedCalibrationError(probs, labels []float64, bins int) float64 {
	n := len(probs)
	if n == 0 || n != len(labels) || bins <= 0 {
		return 0
	}
	ece := 0.0
	for b := 0; b < bins; b++ {
		lo := float64(b) / float64(bins)
		hi := float64(b+1) / float64(bins)
		count, sumP, sumY := 0, 0.0, 0.0
		for i := 0; i < n; i++ {
			inBin := (probs[i] >= lo && probs[i] < hi) || (b == bins-1 && probs[i] >= lo && probs[i] <= hi)
			if inBin {
				count++
				sumP += probs[i]
				sumY += labels[i]
			}
		}
		if count > 0 {
			ece += (float64(count) / float64(n)) * math.Abs(sumY/float64(count)-sumP/float64(count))
		}
	}
	return ece
}

func QuantizeInt8Symmetric(values []float64) (float64, []int8, float64) {
	maxAbs := 0.0
	for _, v := range values {
		if math.Abs(v) > maxAbs {
			maxAbs = math.Abs(v)
		}
	}
	scale := 1.0
	if maxAbs > 0 {
		scale = maxAbs / 127.0
	}
	q := make([]int8, len(values))
	mae := 0.0
	for i, v := range values {
		r := math.Round(v / scale)
		if r > 127 {
			r = 127
		} else if r < -127 {
			r = -127
		}
		q[i] = int8(r)
		mae += math.Abs(v - float64(q[i])*scale)
	}
	if len(values) > 0 {
		mae /= float64(len(values))
	}
	return scale, q, mae
}

func LoraForwardDelta(x []float64, a, b [][]float64, alpha float64, rank int) []float64 {
	if rank < 1 {
		rank = 1
	}
	scale := alpha / float64(rank)
	hidden := make([]float64, len(a))
	for i, row := range a {
		for j, w := range row {
			if j < len(x) {
				hidden[i] += w * x[j]
			}
		}
	}
	out := make([]float64, len(b))
	for i, row := range b {
		for j, w := range row {
			out[i] += w * hidden[j]
		}
		out[i] *= scale
	}
	return out
}

func PopulationStabilityIndex(expected, actual []float64) float64 {
	psi := 0.0
	n := len(expected)
	if len(actual) < n {
		n = len(actual)
	}
	for i := 0; i < n; i++ {
		e := math.Max(1e-6, expected[i])
		a := math.Max(1e-6, actual[i])
		psi += (a - e) * math.Log(a/e)
	}
	return psi
}
