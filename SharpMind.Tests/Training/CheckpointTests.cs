using SharpMind.Core.Tensors;
using SharpMind.Core.Training;
using SharpMind.Training;

namespace SharpMind.Tests.Training;

/// <summary>
/// Verifies <see cref="Checkpoint"/> save/load, in particular that parameters
/// with duplicate names (NormLayer yields a bare <c>LayerNormLayer.weight</c>
/// with no layer index) round-trip correctly by occurrence order.
/// </summary>
public sealed class CheckpointTests
{
    [Fact]
    public void RoundTrip_RestoresDuplicateNamedParametersInOrder()
    {
        string dir = Path.Combine(Path.GetTempPath(), "sm-final-checkpoint-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var a1 = Tensor<float>.From([1f, 2f, 3f], 3);
            using var a2 = Tensor<float>.From([4f, 5f], 2);
            using var e1 = Tensor<float>.From([9f], 1);
            using var pA = new Parameter("LayerNormLayer.weight", a1);
            using var pB = new Parameter("LayerNormLayer.weight", a2);
            using var pE = new Parameter("embedding.weight", e1);
            var source = new List<Parameter> { pA, pB, pE };

            Checkpoint.Save(dir, source);

            using var b1 = Tensor<float>.From([0f, 0f, 0f], 3);
            using var b2 = Tensor<float>.From([0f, 0f], 2);
            using var e2 = Tensor<float>.From([0f], 1);
            using var qA = new Parameter("LayerNormLayer.weight", b1);
            using var qB = new Parameter("LayerNormLayer.weight", b2);
            using var qE = new Parameter("embedding.weight", e2);
            var restored = new List<Parameter> { qA, qB, qE };

            var meta = Checkpoint.Load(dir, restored);

            Assert.Equal(new[] { 1f, 2f, 3f }, Copy(qA));
            Assert.Equal(new[] { 4f, 5f }, Copy(qB));
            Assert.Equal(new[] { 9f }, Copy(qE));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void FindLatest_PicksHighestStepDirectory()
    {
        string dir = Path.Combine(Path.GetTempPath(), "sm-latest-" + Guid.NewGuid().ToString("N"));
        try
        {
            Directory.CreateDirectory(Path.Combine(dir, "step-0000002"));
            Directory.CreateDirectory(Path.Combine(dir, "step-0000001"));
            Directory.CreateDirectory(Path.Combine(dir, "step-0000009"));
            Directory.CreateDirectory(Path.Combine(dir, "step-0000009-final"));
            Directory.CreateDirectory(Path.Combine(dir, "step-0000123"));
            Directory.CreateDirectory(Path.Combine(dir, "unrelated"));

            // Highest parsed step wins (123 > 9 > 2 > 1); non-step dirs ignored.
            Assert.Equal(Path.Combine(dir, "step-0000123"), Checkpoint.FindLatest(dir));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void FindLatest_ParsesNumericSteps_NotLexicographicNames()
    {
        string dir = Path.Combine(Path.GetTempPath(), "sm-latest-numeric-" + Guid.NewGuid().ToString("N"));
        try
        {
            Directory.CreateDirectory(Path.Combine(dir, "step-9"));
            Directory.CreateDirectory(Path.Combine(dir, "step-10"));

            // Non-zero-padded names: "step-9" sorts after "step-10" lexically,
            // so only numeric parsing can pick the real latest step.
            Assert.Equal(Path.Combine(dir, "step-10"), Checkpoint.FindLatest(dir));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void FindLatest_ReturnsNull_WhenMissingOrEmpty()
    {
        string dir = Path.Combine(Path.GetTempPath(), "sm-latest-" + Guid.NewGuid().ToString("N"));
        Assert.Null(Checkpoint.FindLatest(dir));
        try
        {
            Directory.CreateDirectory(dir);
            Directory.CreateDirectory(Path.Combine(dir, "not-a-step"));
            Assert.Null(Checkpoint.FindLatest(dir));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Load_Throws_OnTensorShapeMismatch()
    {
        string dir = Path.Combine(Path.GetTempPath(), "sm-shape-mismatch-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var source = Tensor<float>.From([1f, 2f, 3f], 3);
            using var pSource = new Parameter("layer.weight", source);
            Checkpoint.Save(dir, [pSource]);

            // Loading into a parameter of a different size must fail loudly.
            using var wrong = Tensor<float>.From([0f, 0f, 0f, 0f], 4);
            using var pWrong = new Parameter("layer.weight", wrong);

            var ex = Assert.Throws<InvalidDataException>(() => Checkpoint.Load(dir, [pWrong]));
            Assert.Contains("layer.weight", ex.Message);
            Assert.Contains("4", ex.Message);
            Assert.Contains("3", ex.Message);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Load_Throws_WhenCheckpointIsMissingAParameter()
    {
        string dir = Path.Combine(Path.GetTempPath(), "sm-missing-param-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var a = Tensor<float>.From([1f, 2f], 2);
            using var b = Tensor<float>.From([3f, 4f], 2);
            using var pA = new Parameter("a.weight", a);
            using var pB = new Parameter("b.weight", b);
            Checkpoint.Save(dir, [pA, pB]);

            using var qA = new Parameter("a.weight", new Tensor<float>(2));
            using var qB = new Parameter("b.weight", new Tensor<float>(2));
            using var qC = new Parameter("c.weight", new Tensor<float>(2));

            InvalidDataException ex = Assert.Throws<InvalidDataException>(
                () => Checkpoint.Load(dir, [qA, qB, qC]));
            Assert.Contains("missing", ex.Message);
            Assert.Contains("c.weight", ex.Message);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void ReadTensorElementCount_FindsTensorWithoutLoadingIt()
    {
        string dir = Path.Combine(Path.GetTempPath(), "sm-element-count-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var data = Tensor<float>.Ones(7, 3);
            using var param = new Parameter("EmbeddingTable.weight", data);
            Checkpoint.Save(dir, [param], step: 1);

            Assert.Equal(21L, Checkpoint.ReadTensorElementCount(dir, "EmbeddingTable.weight"));
            Assert.Null(Checkpoint.ReadTensorElementCount(dir, "missing.weight"));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Load_ThrowsClearError_WhenModelFileIsTruncated()
    {
        string dir = Path.Combine(Path.GetTempPath(), "sm-truncated-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var source = Tensor<float>.From([1f, 2f, 3f, 4f], 4);
            using var pSource = new Parameter("layer.weight", source);
            Checkpoint.Save(dir, [pSource]);

            string modelPath = Path.Combine(dir, "model.bin");
            using (var stream = new FileStream(modelPath, FileMode.Open, FileAccess.Write))
                stream.SetLength(stream.Length - sizeof(float));

            using var target = Tensor<float>.From([0f, 0f, 0f, 0f], 4);
            using var pTarget = new Parameter("layer.weight", target);

            var ex = Assert.Throws<InvalidDataException>(() => Checkpoint.Load(dir, [pTarget]));
            Assert.Contains("Unexpected end of checkpoint", ex.Message);
            Assert.Contains("layer.weight", ex.Message);
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Save_Failure_LeavesTheExistingCheckpointIntact()
    {
        string dir = Path.Combine(Path.GetTempPath(), "sm-atomic-" + Guid.NewGuid().ToString("N"));
        try
        {
            using var original = Tensor<float>.From([1f, 2f, 3f], 3);
            using var pOriginal = new Parameter("layer.weight", original);
            Checkpoint.Save(dir, [pOriginal], step: 7);
            string originalMeta = File.ReadAllText(Path.Combine(dir, "meta.json"));

            using var replacement = Tensor<float>.From([9f, 9f, 9f], 3);
            using var pReplacement = new Parameter("layer.weight", replacement);

            Assert.Throws<InvalidOperationException>(() =>
                Checkpoint.Save(dir, Failing(pReplacement)));

            Assert.Equal(originalMeta, File.ReadAllText(Path.Combine(dir, "meta.json")));

            using var restored = Tensor<float>.From([0f, 0f, 0f], 3);
            using var pRestored = new Parameter("layer.weight", restored);
            Checkpoint.Load(dir, [pRestored]);
            Assert.Equal(new[] { 1f, 2f, 3f }, Copy(pRestored));
        }
        finally
        {
            if (Directory.Exists(dir)) Directory.Delete(dir, recursive: true);
        }

        static IEnumerable<Parameter> Failing(Parameter p)
        {
            yield return p;
            throw new InvalidOperationException("simulated write failure");
        }
    }

    private static float[] Copy(Parameter p)
    {
        var span = p.Data.Data;
        var result = new float[span.Length];
        span.CopyTo(result);
        return result;
    }
}