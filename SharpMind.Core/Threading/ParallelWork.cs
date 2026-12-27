using System.Runtime.ExceptionServices;

namespace SharpMind.Core.Threading;

/// <summary>
/// Low-allocation fork/join over a persistent worker set for the decode-hot kernels.
///
/// <see cref="Parallel.For(int, int, Action{int})"/> allocates a closure plus its internal
/// loop state and tasks on every call (~2 KB in the wide matmul path). Decode runs one call
/// per projection per layer, so that adds up to hundreds of KB of garbage per token. This
/// keeps background workers parked between jobs and hands out work through one shared
/// cursor. Concurrent or re-entrant callers fall back to Parallel.For so tests and parallel
/// sessions keep their existing behaviour.
///
/// The compute budget is capped by <see cref="MaxThreads"/> (default
/// <see cref="Environment.ProcessorCount"/>, or the <c>SHARPMIND_THREADS</c> environment
/// variable when set). Consumers that share a machine with training or another process can
/// lower it at startup; workers are created once and only the first N are woken per job.
/// </summary>
public static class ParallelWork
{
    /// <summary>Environment variable read at startup for the initial <see cref="MaxThreads"/>.</summary>
    public const string ThreadsEnvironmentVariable = "SHARPMIND_THREADS";

    private static int s_maxThreads = ResolveInitialMaxThreads();

    /// <summary>
    /// Maximum compute threads for decode/prefill work, including the calling thread.
    /// Clamped to <c>1..Environment.ProcessorCount</c>. Set before starting inference (or set
    /// <see cref="ThreadsEnvironmentVariable"/> in the process environment) when sharing a
    /// machine. Defaults to all logical processors.
    /// </summary>
    public static int MaxThreads
    {
        get => Volatile.Read(ref s_maxThreads);
        set
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(value, 1);
            Volatile.Write(ref s_maxThreads, Math.Min(value, Environment.ProcessorCount));
        }
    }

    private static int ResolveInitialMaxThreads()
    {
        int logical = Math.Max(1, Environment.ProcessorCount);
        string? configured = Environment.GetEnvironmentVariable(ThreadsEnvironmentVariable);
        if (!string.IsNullOrWhiteSpace(configured) &&
            int.TryParse(configured.Trim(), out int value) && value > 0)
            return Math.Min(value, logical);
        return logical;
    }

    internal static void For(int from, int to, Action<int> body)
    {
        ArgumentNullException.ThrowIfNull(body);
        if (from >= to) return;

        int budget = MaxThreads;
        if (to - from == 1 || budget <= 1)
        {
            for (int i = from; i < to; i++) body(i);
            return;
        }

        if (!WorkerPool.Instance.TryRun(from, to, body, budget))
            Parallel.For(from, to, new ParallelOptions { MaxDegreeOfParallelism = budget }, body);
    }

    private sealed class WorkerPool
    {
        public static readonly WorkerPool Instance = new();

        private readonly object _gate = new();
        private readonly Thread[] _workers;
        private readonly int _workerCount;
        private Action<int>? _body;
        private int _next;
        private int _to;
        private int _generation;
        private int _remaining;
        private int _activeWorkers;
        private bool _busy;
        private Exception? _exception;

        private WorkerPool()
        {
            _workerCount = Math.Max(0, Environment.ProcessorCount - 1);
            _workers = new Thread[_workerCount];
            for (int i = 0; i < _workerCount; i++)
            {
                int id = i;
                var thread = new Thread(() => WorkerLoop(id))
                {
                    IsBackground = true,
                    Name = $"SharpMind parallel worker {id + 1}",
                };
                _workers[i] = thread;
                thread.Start();
            }
        }

        public bool TryRun(int from, int to, Action<int> body, int budget)
        {
            lock (_gate)
            {
                int active = Math.Clamp(budget - 1, 0, _workerCount);
                if (_busy || active <= 0) return false;
                _busy = true;
                _activeWorkers = active;
                _body = body;
                _to = to;
                _next = from - 1;
                _exception = null;
                _remaining = active;
                _generation++;
                Monitor.PulseAll(_gate);
            }

            try
            {
                Drain();
            }
            catch (Exception ex)
            {
                lock (_gate) _exception ??= ex;
            }

            Exception? failure;
            lock (_gate)
            {
                while (_remaining > 0) Monitor.Wait(_gate);
                failure = _exception;
                _busy = false;
                _body = null;
            }

            if (failure is not null) ExceptionDispatchInfo.Capture(failure).Throw();
            return true;
        }

        private void Drain()
        {
            while (true)
            {
                int i = Interlocked.Increment(ref _next);
                if (i >= _to) break;
                _body!(i);
            }
        }

        private void WorkerLoop(int id)
        {
            int seen = 0;
            while (true)
            {
                Action<int> body;
                lock (_gate)
                {
                    while (_generation == seen || id >= _activeWorkers) Monitor.Wait(_gate);
                    seen = _generation;
                    body = _body!;
                }

                try
                {
                    Drain();
                }
                catch (Exception ex)
                {
                    lock (_gate) _exception ??= ex;
                }
                finally
                {
                    lock (_gate)
                    {
                        if (--_remaining == 0) Monitor.PulseAll(_gate);
                    }
                }
            }
        }
    }
}
