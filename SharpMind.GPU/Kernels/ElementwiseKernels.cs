using ILGPU;

namespace SharpMind.GPU.Kernels;

internal static class ElementwiseKernels
{
    public static void AddInPlace(Index1D i, ArrayView<float> dst, ArrayView<float> src) => dst[i] += src[i];
    public static void Copy(Index1D i, ArrayView<float> dst, ArrayView<float> src) => dst[i] = src[i];
    public static void AddBiasRows(Index1D i, ArrayView<float> x, ArrayView<float> bias, int cols) => x[i] += bias[i % cols];
    public static void Scale(Index1D i, ArrayView<float> x, float s) => x[i] *= s;
    public static void EmbedGather(Index1D i, ArrayView<float> x, ArrayView<float> table, ArrayView<int> ids, int cols)
    {
        int t = i / cols, d = i % cols;
        x[i] = table[(long)ids[t] * cols + d];
    }

    /// <summary>dst[col] += sum over rows of src[row, col] - bias gradients and similar row reductions.</summary>
    public static void SumRows(Index1D colIndex, ArrayView<float> dst, ArrayView<float> src, int rows, int cols)
    {
        int col = colIndex;
        float sum = 0f;
        for (int r = 0; r < rows; r++)
            sum += src[(long)r * cols + col];
        dst[col] += sum;
    }

    /// <summary>
    /// Embedding scatter-add: for each position t and hidden column d, adds dx[t, d] into
    /// dTable[ids[t], d]. Duplicate token ids need atomics.
    /// </summary>
    public static void EmbeddingGradScatter(Index1D i, ArrayView<float> dTable, ArrayView<float> dx, ArrayView<int> ids, int cols)
    {
        int t = i / cols, d = i % cols;
        int id = ids[t];
        Atomic.Add(ref dTable[(long)id * cols + d], dx[i]);
    }
}
