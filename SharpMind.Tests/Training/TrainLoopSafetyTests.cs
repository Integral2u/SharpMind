using SharpMind.Core;
using SharpMind.Core.Tensors;
using SharpMind.Core.Training;
using SharpMind.Data;
using SharpMind.Data.Batching;
using SharpMind.Data.Pipeline;
using SharpMind.Data.Pipeline.Stages;
using SharpMind.Data.Sources;
using SharpMind.Model;
using SharpMind.Model.Config;
using SharpMind.Training;
using SharpMind.Training.Optimizers;
using SharpMind.Training.Schedulers;

namespace SharpMind.Tests.Training;

/// <summary>
/// Guards for "one bad step must not poison the model/checkpoint stream":
/// non-finite loss or gradients, validation/best-save failures, SIMD grad-norm
/// routing, and a cancelled partial accumulation window's data cursor.
/// </summary>
public sealed class TrainLoopSafetyTests : IDisposable
{
    private readonly TempDirectory _dir = new();
    public void Dispose() => _dir.Dispose();

    private static ModelConfig Cfg => new()
    {
        VocabSize = 16, HiddenDim = 8, NumLayers = 1, NumHeads = 2, NumKvHeads = 2,
        FfnDim = 16, MaxSeqLen = 16,
    };

    private DataLoader Loader()
    {
        string path = _dir.Write("corpus.txt",
            string.Join('\n', Enumerable.Range(0, 40).Select(i => $"the quick fox jumps over the lazy dog number {i}")));
        var pipeline = CleaningPipeline.From(new TextFileSource(path)).Pipe(new NormaliseWhitespace());
        return new DataLoader(pipeline, s => TestTokens.Encode(s, 16), new PackingBatcher(batchSize: 2, maxSeqLen: 16));
    }

    private static (Transformer Model, List<Parameter> Parameters, SharpMindConfig Config) MakeModel()
    {
        var sharpConfig = SharpMindConfig.Gpt with { Hardware = HardwareTier.Scalar };
        var weights = ModelFactory.CreateForTraining(Cfg, sharpConfig);
        WeightInitializer.InitializeRandomly(weights, 1234);
        var model = ModelFactory.CreateTrainingTransformer(weights, sharpConfig);
        return (model, model.Parameters().ToList(), sharpConfig);
    }

    private sealed class ValueEngine(Parameter target, float gradDelta, float loss, Action? onForward = null) : ITrainingEngine
    {
        public string Description => "test";
        public float ForwardBackward(TrainingBatch batch, CancellationToken cancellationToken = default)
        {
            target.Grad.Data[0] += gradDelta;
            onForward?.Invoke();
            return loss;
        }
        public void Dispose() { }
    }

    private sealed class SpyTrainingOps : TrainingOps
    {
        public int NormCalls { get; private set; }
        public override void AdamWUpdate(
            Span<float> data, Span<float> grad, Span<float> m, Span<float> v,
            float beta1, float beta2, float bc1, float bc2, float lr, float epsilon, float decay)
            => throw new InvalidOperationException("optimizer update should go through RecordingOptimizer");
        public override float L2NormSq(ReadOnlySpan<float> data)
        {
            NormCalls++;
            float sum = 0f;
            foreach (float v in data) sum += v * v;
            return sum;
        }
    }

    [Theory]
    [InlineData(0f)]
    [InlineData(1f)]
    public async Task NonFiniteGradient_ThrowsBeforeOptimizerUpdate(float gradClipNorm)
    {
        var (model, parameters, sharpConfig) = MakeModel();
        using (model)
        {
            var optimizer = new RecordingOptimizer(parameters);
            var engine = new ValueEngine(parameters[0], gradDelta: float.NaN, loss: 1f);
            var loop = new TrainLoop(
                model, parameters, Loader(), optimizer,
                new ConstantScheduler(0.01f),
                TrainingOpsFactory.Create(sharpConfig),
                smmConfig: sharpConfig,
                config: new TrainConfig
                {
                    TotalSteps = 1, GradAccumSteps = 1, GradClipNorm = gradClipNorm,
                    LogInterval = 1, CheckpointInterval = 0,
                },
                engine: engine);

            InvalidOperationException ex = await Assert.ThrowsAsync<InvalidOperationException>(
                () => loop.RunAsync());

            Assert.Contains("Non-finite loss or gradient at step 1", ex.Message);
            Assert.Equal(0, optimizer.Step);
            Assert.All(parameters[0].Data.Data.ToArray(), v => Assert.True(float.IsFinite(v)));
        }
    }

    [Fact]
    public async Task NonFiniteLoss_ThrowsBeforeOptimizerUpdate()
    {
        var (model, parameters, sharpConfig) = MakeModel();
        using (model)
        {
            var optimizer = new RecordingOptimizer(parameters);
            var engine = new ValueEngine(parameters[0], gradDelta: 1f, loss: float.NaN);
            var loop = new TrainLoop(
                model, parameters, Loader(), optimizer,
                new ConstantScheduler(0.01f),
                TrainingOpsFactory.Create(sharpConfig),
                smmConfig: sharpConfig,
                config: new TrainConfig
                {
                    TotalSteps = 1, GradAccumSteps = 1, GradClipNorm = 0f,
                    LogInterval = 1, CheckpointInterval = 0,
                },
                engine: engine);

            InvalidOperationException ex = await Assert.ThrowsAsync<InvalidOperationException>(
                () => loop.RunAsync());

            Assert.Contains("Non-finite loss or gradient at step 1", ex.Message);
            Assert.Equal(0, optimizer.Step);
        }
    }

    [Fact]
    public async Task ClipGlobalNorm_UsesInjectedTrainingOps()
    {
        var (model, parameters, sharpConfig) = MakeModel();
        using (model)
        {
            var optimizer = new RecordingOptimizer(parameters);
            var ops = new SpyTrainingOps();
            var engine = new ValueEngine(parameters[0], gradDelta: 2f, loss: 1f);
            var norms = new List<float>();
            var loop = new TrainLoop(
                model, parameters, Loader(), optimizer,
                new ConstantScheduler(0.01f), ops,
                smmConfig: sharpConfig,
                config: new TrainConfig
                {
                    TotalSteps = 1, GradAccumSteps = 2, GradClipNorm = 0.5f,
                    LogInterval = 1, CheckpointInterval = 0,
                },
                engine: engine);

            await loop.RunAsync(onStep: r => norms.Add(r.GradNorm));

            Assert.True(ops.NormCalls > 0, "TrainLoop must use the TrainingOps overload for gradient norms.");
            Assert.Single(norms);
            Assert.Equal(2f, norms[0], precision: 5);
            Assert.Equal(0.5f, optimizer.UpdatedGradient, precision: 5);
        }
    }

    [Fact]
    public async Task FailedValidation_IsLoggedAndTrainingContinues()
    {
        var (model, parameters, sharpConfig) = MakeModel();
        using (model)
        {
            var optimizer = new RecordingOptimizer(parameters);
            var logs = new List<string>();
            var loop = new TrainLoop(
                model, parameters, Loader(), optimizer,
                new ConstantScheduler(0.01f),
                TrainingOpsFactory.Create(sharpConfig),
                smmConfig: sharpConfig,
                config: new TrainConfig
                {
                    TotalSteps = 1, GradAccumSteps = 1, LogInterval = 1,
                    EvalInterval = 1, CheckpointInterval = 0,
                },
                engine: new ValueEngine(parameters[0], gradDelta: 1f, loss: 1f));

            await loop.RunAsync(
                evaluate: _ => throw new InvalidOperationException("validation boom"),
                log: logs.Add);

            Assert.Equal(1, optimizer.Step);
            Assert.Contains(logs, line => line.Contains("Validation failed at step 1")
                && line.Contains("validation boom"));
        }
    }

    [Fact]
    public async Task FailedBestCheckpointSave_IsLoggedAndDoesNotStopTraining()
    {
        var (model, parameters, sharpConfig) = MakeModel();
        using (model)
        {
            var optimizer = new RecordingOptimizer(parameters);
            var logs = new List<string>();
            string blocker = _dir.Write("not-a-directory", "blocker");
            var loop = new TrainLoop(
                model, parameters, Loader(), optimizer,
                new ConstantScheduler(0.01f),
                TrainingOpsFactory.Create(sharpConfig),
                smmConfig: sharpConfig,
                config: new TrainConfig
                {
                    TotalSteps = 1, GradAccumSteps = 1, LogInterval = 1,
                    EvalInterval = 1, CheckpointInterval = 0,
                    CheckpointDir = blocker,
                },
                engine: new ValueEngine(parameters[0], gradDelta: 1f, loss: 1f));

            await loop.RunAsync(
                evaluate: _ => new EvalResult { Loss = 0.5f },
                log: logs.Add);

            Assert.Equal(1, optimizer.Step);
            Assert.Contains(logs, line => line.Contains("Could not save best checkpoint at step 1"));
        }
    }

    [Fact]
    public async Task Cancel_MidAccumulation_DoesNotAdvanceCommittedDataCursor()
    {
        var (model, parameters, sharpConfig) = MakeModel();
        using (model)
        {
            var optimizer = new RecordingOptimizer(parameters);
            using var cts = new CancellationTokenSource();
            var engine = new ValueEngine(parameters[0], gradDelta: 1f, loss: 1f, onForward: () => cts.Cancel());
            string checkpointDir = Path.Combine(_dir.Path, "mid-accum");
            var loop = new TrainLoop(
                model, parameters, Loader(), optimizer,
                new ConstantScheduler(0.01f),
                TrainingOpsFactory.Create(sharpConfig),
                smmConfig: sharpConfig,
                config: new TrainConfig
                {
                    TotalSteps = 2, GradAccumSteps = 2, LogInterval = 1,
                    CheckpointInterval = 1, CheckpointDir = checkpointDir, KeepRecent = 5,
                },
                engine: engine);

            await Assert.ThrowsAnyAsync<OperationCanceledException>(
                () => loop.RunAsync(cancellationToken: cts.Token));

            Assert.Equal(0, optimizer.Step);
            string interrupted = Path.Combine(checkpointDir, "step-0000000");
            Assert.True(Directory.Exists(interrupted));
            CheckpointMeta meta = Checkpoint.ReadMeta(interrupted);
            Assert.Equal("interrupted", meta.Note);
            Assert.Equal("0", meta.Extra["batchesConsumed"]);
            Assert.Equal("0", meta.Extra["tokensSeen"]);
        }
    }
}
