using Xunit;

namespace PytorchLoraTabularKit;

public sealed class CoreEngineTests
{
    [Fact]
    public void SigmoidTemperatureScalingWorks()
    {
        Assert.Equal(0.5, CoreEngine.Sigmoid(0.0, 1.0), 6);
        Assert.True(CoreEngine.Sigmoid(2.0, 1.0) > CoreEngine.Sigmoid(2.0, 2.0));
    }

    [Fact]
    public void Int8QuantizationHasLowMae()
    {
        Assert.True(CoreEngine.QuantizeInt8Mae(new[] { -1.0, -0.25, 0.0, 0.5, 1.0 }) < 0.01);
    }

    [Fact]
    public void LoraForwardDeltaComputesExactProjection()
    {
        var d = CoreEngine.LoraForwardDelta(new[] { 1.0, 2.0 }, new[] { new[] { 1.0, 0.0 }, new[] { 0.0, 1.0 } }, new[] { new[] { 2.0, 1.0 } }, 4.0, 2);
        Assert.Equal(8.0, d[0], 6);
    }

    [Fact]
    public void PsiDetectsDistributionDrift()
    {
        Assert.True(CoreEngine.PopulationStabilityIndex(new[] { 0.5, 0.5 }, new[] { 0.85, 0.15 }) > 0.2);
    }
}
