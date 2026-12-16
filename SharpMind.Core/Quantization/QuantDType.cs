namespace SharpMind.Core.Quantization;

public enum QuantDType : uint
{
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7,
    Q8_0 = 8, Q8_1 = 9, Q2_K = 10, Q3_K = 11, Q4_K = 12,
    Q5_K = 13, Q6_K = 14, Q8_K = 15,
    BF16 = 30, // bfloat16 (raw 16-bit; element-is-own-block), canonical GGUF id 30
    Q1_0 = 41, // 1-bit sign quant (block_q1_0: d[2]+qs[16]=18B, 128 el)
    Q2_0 = 42, // 2-bit signed (block_q2_0: d[2]+qs[16]=18B, 64 el)
    IQ1_S = 19, // 1-bit importance (block_iq1_s: d[2]+qs[32]+qh[16]=50B, 256 el)
    IQ4_NL = 20, // 4-bit non-linear (block_iq4_nl: d[2]+qs[16]=18B, 32 el)
    MXFP4 = 39, // 4-bit E2M1 + E8M0 per 32 (block_mxfp4: e[1]+qs[16]=17B, 32 el). Decode only.
    IQ4_XS = 43, // 4-bit non-linear, 256-block (block_iq4_xs: d[2]+sh[2]+sl[4]+qs[128]=136B). Decode only.
    IQ2_XXS = 44, // 2-bit grid, 256-block (block_iq2_xxs: d[2]+qs[64]=66B). Decode only.
    IQ2_XS = 45, // 2-bit grid + 4-bit scales (block_iq2_xs: d[2]+qs[64]+scales[8]=74B). Decode only.
    IQ3_XXS = 46, // 3-bit grid, 256-block (block_iq3_xxs: d[2]+qs[64]+signs[32]=98B). Decode only.
    IQ2_S = 47, // 2-bit grid + qh + signs (block_iq2_s: d[2]+qs[64]+qh[8]+scales[8]=82B). Decode only.
    IQ3_S = 48, // 3-bit grid + qh + signs (block_iq3_s: d[2]+qs[64]+qh[8]+signs[32]+scales[4]=110B). Decode only.
    IQ1_M = 21, // 1-bit importance medium (block_iq1_m: qs[32]+qh[16]+scales[8]=56B, 256 el)
    TQ1_0 = 22, // ternary 1.6875bpw (block_tq1_0: qs[48]+qh[4]+d[2]=54B, 256 el)
    TQ2_0 = 23, // ternary 2.0625bpw (block_tq2_0: qs[64]+d[2]=66B, 256 el)
    PTQ1_0 = 143, // ternary 1.75bpw, group-128 (block_ptq1_0: qs[24]+qh[2]+d[2]=28B, 128 el)
    // Integer raw types (unquantized, element-is-own-block)
    I8 = 16, I16 = 17, I32 = 18,
    // K-quant variant aliases (not real GGML types; identical block format to base)
    Q2_K_S = 100, Q3_K_S = 101, Q3_K_M = 102, Q3_K_L = 103,
    Q4_K_S = 104, Q4_K_M = 105, Q5_K_S = 106, Q5_K_M = 107,
    Q6_K_S = 108,
}
