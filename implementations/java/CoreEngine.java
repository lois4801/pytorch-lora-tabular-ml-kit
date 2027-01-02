// Tabular LoRA Adapter Projection & Calibration Engine — Java 21 Reference Implementation (pytorch-lora-tabular-ml-kit)
public final class CoreEngine {
    public static double sigmoid(double x, double temperature) {
        return 1.0 / (1.0 + Math.exp(-x / Math.max(1e-6, temperature)));
    }

    public static double expectedCalibrationError(double[] probs, double[] labels, int bins) {
        int n = probs.length;
        if (n == 0 || n != labels.length || bins <= 0) return 0.0;
        double ece = 0.0;
        for (int b = 0; b < bins; b++) {
            double lo = (double) b / bins, hi = (double) (b + 1) / bins;
            int count = 0;
            double sumP = 0.0, sumY = 0.0;
            for (int i = 0; i < n; i++) {
                boolean inBin = (probs[i] >= lo && probs[i] < hi) || (b == bins - 1 && probs[i] >= lo && probs[i] <= hi);
                if (inBin) { count++; sumP += probs[i]; sumY += labels[i]; }
            }
            if (count > 0) ece += ((double) count / n) * Math.abs(sumY / count - sumP / count);
        }
        return ece;
    }

    public static double quantizeInt8Mae(double[] values) {
        double maxAbs = 0.0;
        for (double v : values) maxAbs = Math.max(maxAbs, Math.abs(v));
        double scale = maxAbs == 0.0 ? 1.0 : maxAbs / 127.0;
        double mae = 0.0;
        for (double v : values) {
            long q = Math.max(-127, Math.min(127, Math.round(v / scale)));
            mae += Math.abs(v - q * scale);
        }
        return values.length == 0 ? 0.0 : mae / values.length;
    }

    public static double[] loraForwardDelta(double[] x, double[][] a, double[][] b, double alpha, int rank) {
        double scale = alpha / Math.max(1, rank);
        double[] hidden = new double[a.length];
        for (int i = 0; i < a.length; i++)
            for (int j = 0; j < Math.min(a[i].length, x.length); j++)
                hidden[i] += a[i][j] * x[j];
        double[] out = new double[b.length];
        for (int i = 0; i < b.length; i++) {
            for (int j = 0; j < b[i].length; j++) out[i] += b[i][j] * hidden[j];
            out[i] *= scale;
        }
        return out;
    }
}
