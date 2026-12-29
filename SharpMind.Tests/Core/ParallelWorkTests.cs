using SharpMind.Core.Threading;
using Xunit;

namespace SharpMind.Tests.Core;

public class ParallelWorkTests
{
    [Theory]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(5)]
    [InlineData(64)]
    [InlineData(257)]
    public void RunsEveryIndexOnce(int count)
    {
        var seen = new int[count];
        ParallelWork.For(0, count, i => Interlocked.Increment(ref seen[i]));
        Assert.All(seen, value => Assert.Equal(1, value));
    }

    [Fact]
    public void ReentrantAndConcurrentCallersStillCoverEveryIndex()
    {
        const int callers = 24, perCaller = 37;
        long total = 0;
        Parallel.For(0, callers, new ParallelOptions { MaxDegreeOfParallelism = 8 }, _ =>
            ParallelWork.For(0, perCaller, i => Interlocked.Add(ref total, i + 1)));

        long expected = callers * ((long)perCaller * (perCaller + 1) / 2);
        Assert.Equal(expected, total);
    }

    [Fact]
    public void WorkerExceptionPropagatesAndPoolRecovers()
    {
        Assert.ThrowsAny<Exception>(() =>
            ParallelWork.For(0, 12, i =>
            {
                if (i == 5) throw new InvalidOperationException("worker boom");
            }));

        var seen = new int[12];
        ParallelWork.For(0, 12, i => Interlocked.Increment(ref seen[i]));
        Assert.All(seen, value => Assert.Equal(1, value));
    }

    [Fact]
    public void MaxThreadsKnobCapsWorkersAndRestores()
    {
        int old = ParallelWork.MaxThreads;
        try
        {
            ParallelWork.MaxThreads = 2;
            Assert.Equal(Math.Min(2, Environment.ProcessorCount), ParallelWork.MaxThreads);
            var seen = new int[64];
            ParallelWork.For(0, seen.Length, i => Interlocked.Increment(ref seen[i]));
            Assert.All(seen, value => Assert.Equal(1, value));
        }
        finally
        {
            ParallelWork.MaxThreads = old;
        }
    }
}
