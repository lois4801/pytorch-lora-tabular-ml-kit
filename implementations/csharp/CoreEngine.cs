// Tabular LoRA Adapter Projection & Calibration Engine — C# / .NET 8 Reference Implementation (pytorch-lora-tabular-ml-kit)
namespace PytorchLoraTabularKit;

public static class CoreEngine
{
    public static double Sigmoid(double x, double temperature = 1.0) =>
        1.0 / (1.0 + Math.Exp(-x / Math.Max(1e-6, temperature)));

    public static double QuantizeInt8Mae(IReadOnlyList<double> values)
    {
        if (values.Count == 0) return 0.0;
        var maxAbs = values.Max(v => Math.Abs(v));
        var scale = maxAbs == 0.0 ? 1.0 : maxAbs / 127.0;
        return values.Average(v =>
        {
            var q = Math.Clamp(Math.Round(v / scale), -127.0, 127.0);
            return Math.Abs(v - q * scale);
        });
    }

    public static double[] LoraForwardDelta(double[] x, double[][] a, double[][] b, double alpha = 16.0, int rank = 4)
    {
        var scale = alpha / Math.Max(1, rank);
        var hidden = new double[a.Length];
        for (var i = 0; i < a.Length; i++)
            for (var j = 0; j < Math.Min(a[i].Length, x.Length); j++)
                hidden[i] += a[i][j] * x[j];
        var output = new double[b.Length];
        for (var i = 0; i < b.Length; i++)
        {
            for (var j = 0; j < b[i].Length; j++) output[i] += b[i][j] * hidden[j];
            output[i] *= scale;
        }
        return output;
    }

    public static double PopulationStabilityIndex(IReadOnlyList<double> expected, IReadOnlyList<double> actual)
    {
        var n = Math.Min(expected.Count, actual.Count);
        var psi = 0.0;
        for (var i = 0; i < n; i++)
        {
            var e = Math.Max(1e-6, expected[i]);
            var a = Math.Max(1e-6, actual[i]);
            psi += (a - e) * Math.Log(a / e);
        }
        return psi;
    }
}
