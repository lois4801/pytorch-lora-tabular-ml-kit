public final class CoreEngineTest {
    private static void check(boolean cond, String msg) {
        if (!cond) throw new AssertionError(msg);
    }

    public static void main(String[] args) {
        check(Math.abs(CoreEngine.sigmoid(0.0, 1.0) - 0.5) < 1e-9, "sigmoid failed");
        double ece = CoreEngine.expectedCalibrationError(new double[]{0.1, 0.2, 0.8, 0.9}, new double[]{0, 0, 1, 1}, 4);
        check(ece < 0.2, "ECE failed");
        check(CoreEngine.quantizeInt8Mae(new double[]{-1.0, -0.25, 0.0, 0.5, 1.0}) < 0.01, "quantization failed");
        double[] d = CoreEngine.loraForwardDelta(new double[]{1, 2}, new double[][]{{1, 0}, {0, 1}}, new double[][]{{2, 1}}, 4.0, 2);
        check(d.length == 1 && Math.abs(d[0] - 8.0) < 1e-9, "LoRA delta failed");
        System.out.println("Java CoreEngineTest passed (4/4)");
    }
}
