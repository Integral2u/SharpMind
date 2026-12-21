using ILGPU;
using ILGPU.Algorithms;

namespace SharpMind.GPU.Kernels;

/// <summary>One thread per row. // ponytail: row-per-thread reductions; warp-reduce when rows get long.</summary>
internal static class NormKernels
{
    // y = x·rInv·w, rInv = 1/sqrt(mean(x²)+eps)        (NormLayer.ForwardWithState for RmsNormLayer)
    public static void RmsNormFwd(Index1D row, ArrayView<float> y, ArrayView<float> rInvOut, ArrayView<float> x, ArrayView<float> w, int d, float eps)
    {
        long b = (long)(int)row * d;
        float ss = 0f;
        for (int i = 0; i < d; i++) { float v = x[b + i]; ss += v * v; }
        float rInv = 1f / XMath.Sqrt(ss / d + eps);
        rInvOut[row] = rInv;
        for (int i = 0; i < d; i++) y[b + i] = x[b + i] * rInv * w[i];
    }

    // y = (x − mean)·rInv·w + b, rInv = 1/sqrt(var(x)+eps)  (LayerNormLayer)
    public static void LayerNormFwd(Index1D row, ArrayView<float> y, ArrayView<float> x, ArrayView<float> w, ArrayView<float> b, int d, float eps)
    {
        long offset = (long)(int)row * d;
        float mean = 0f;
        for (int i = 0; i < d; i++) mean += x[offset + i];
        mean /= d;
        float variance = 0f;
        for (int i = 0; i < d; i++) { float v = x[offset + i] - mean; variance += v * v; }
        float rInv = 1f / XMath.Sqrt(variance / d + eps);
        for (int i = 0; i < d; i++) y[offset + i] = (x[offset + i] - mean) * rInv * w[i] + b[i];
    }

    // g = dy·w ; dx = rInv·(g − xNorm·mean(g·xNorm)), xNorm = x·rInv   (GradientMapping.RMSNorm, frozen w)
    public static void RmsNormBwd(Index1D row, ArrayView<float> dx, ArrayView<float> dy, ArrayView<float> x, ArrayView<float> rInv, ArrayView<float> w, int d)
    {
        long b = (long)(int)row * d;
        float r = rInv[row];
        float mean = 0f;
        for (int i = 0; i < d; i++) mean += dy[b + i] * w[i] * x[b + i] * r;
        mean /= d;
        for (int i = 0; i < d; i++) dx[b + i] = r * (dy[b + i] * w[i] - x[b + i] * r * mean);
    }

    // dW[d] += sum_rows(dy[row,d] * x[row,d] * rInv[row])   (GradientMapping.RMSNorm, trainable w)
    public static void RmsNormWeightGrad(Index1D colIndex, ArrayView<float> dW, ArrayView<float> dy, ArrayView<float> x, ArrayView<float> rInv, int rows, int d)
    {
        int col = colIndex;
        float sum = 0f;
        for (int r = 0; r < rows; r++)
        {
            long offset = (long)r * d + col;
            sum += dy[offset] * x[offset] * rInv[r];
        }
        dW[col] += sum;
    }
}
