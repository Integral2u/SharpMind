using System.Runtime.ExceptionServices;

namespace SharpMind.Core.Threading;

/// <summary>
/// Low-allocation fork/join over a persistent worker set for the decode-hot kernels.
///
/// <see cref="Parallel.For(int, int, Action{int})"/> allocates a closure plus its internal
/// loop state and tasks on every call (~2 KB in the wide matmul path). Decode runs one call
/// per projection per layer, so that adds up to hundreds of KB of garbage per token. This
/// keeps <c>ProcessorCount - 1</c> background workers parked between jobs and hands out work
/// through one shared cursor. Concurrent or re-entrant callers fall back to Parallel.For so
/// tests and parallel sessions keep their existing behaviour.
/// </summary>
internal static class ParallelWork
{
    public static void For(int from, int to, Action<int> body)
    {
        ArgumentNullException.ThrowIfNull(body);
        if (from >= to) return;

        if (to - from == 1 || Environment.ProcessorCount <= 1)
        {
            for (int i = from; i < to; i++) body(i);
            return;
        }

        if (!WorkerPool.Instance.TryRun(from, to, body))
            Parallel.For(from, to, body);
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
        private bool _busy;
        private Exception? _exception;

        private WorkerPool()
        {
            _workerCount = Math.Max(0, Environment.ProcessorCount - 1);
            _workers = new Thread[_workerCount];
            for (int i = 0; i < _workerCount; i++)
            {
                int id = i;
                var thread = new Thread(WorkerLoop)
                {
                    IsBackground = true,
                    Name = $"SharpMind parallel worker {id + 1}",
                };
                _workers[i] = thread;
                thread.Start();
            }
        }

        public bool TryRun(int from, int to, Action<int> body)
        {
            lock (_gate)
            {
                if (_busy || _workerCount == 0) return false;
                _busy = true;
                _body = body;
                _to = to;
                _next = from - 1;
                _exception = null;
                _remaining = _workerCount;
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

        private void WorkerLoop()
        {
            int seen = 0;
            while (true)
            {
                Action<int> body;
                lock (_gate)
                {
                    while (_generation == seen) Monitor.Wait(_gate);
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
