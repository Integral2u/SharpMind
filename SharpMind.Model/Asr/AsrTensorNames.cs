namespace SharpMind.Model.Asr;

/// <summary>
/// Maps canonical tensor roles to the naming convention of a checkpoint. The
/// NVIDIA <c>asr</c> files, transcribe.cpp's <c>stt.parakeet.*</c> files and
/// CrispASR's <c>parakeet.*</c> files describe the same network with different
/// names; the runtime loads everything through this map.
/// </summary>
internal sealed class AsrTensorNames
{
    private readonly AsrTensorLayout _layout;

    private AsrTensorNames(AsrTensorLayout layout) => _layout = layout;

    public static AsrTensorNames For(AsrTensorLayout layout) => new(layout);

    public string LayerRoot(int layer) =>
        _layout == AsrTensorLayout.ParakeetHandy ? $"enc.blocks.{layer}." : $"encoder.layers.{layer}.";

    public string PrePrefix => _layout switch
    {
        AsrTensorLayout.Nvidia => "encoder.pre_encode",
        AsrTensorLayout.ParakeetHandy => "enc.pre_encode",
        _ => "encoder.pre",
    };

    public string AttnQ => Attn("q");
    public string AttnK => Attn("k");
    public string AttnV => Attn("v");
    public string AttnOut => Attn("out");
    public string AttnPos => _layout switch
    {
        AsrTensorLayout.Nvidia => "self_attn.linear_pos",
        AsrTensorLayout.ParakeetHandy => "attn.linear_pos",
        _ => "attn.pos",
    };

    private string Attn(string name) => _layout switch
    {
        AsrTensorLayout.Nvidia => $"self_attn.linear_{name}",
        AsrTensorLayout.ParakeetHandy => $"attn.linear_{name}",
        _ => $"attn.{name}",
    };

    public string PosBiasU => _layout == AsrTensorLayout.Nvidia ? "self_attn.pos_bias_u" : "attn.pos_bias_u";
    public string PosBiasV => _layout == AsrTensorLayout.Nvidia ? "self_attn.pos_bias_v" : "attn.pos_bias_v";

    public string ConvPw1 => _layout switch
    {
        AsrTensorLayout.Nvidia => "conv.pointwise_conv1",
        AsrTensorLayout.ParakeetHandy => "conv.pointwise1",
        _ => "conv.pw1",
    };

    public string ConvPw2 => _layout switch
    {
        AsrTensorLayout.Nvidia => "conv.pointwise_conv2",
        AsrTensorLayout.ParakeetHandy => "conv.pointwise2",
        _ => "conv.pw2",
    };

    public string ConvDepthwise => _layout switch
    {
        AsrTensorLayout.Nvidia => "conv.depthwise_conv",
        AsrTensorLayout.ParakeetHandy => "conv.depthwise",
        _ => "conv.dw",
    };

    public string ConvNorm => _layout == AsrTensorLayout.Nvidia ? "conv.batch_norm" : "conv.bn";

    public string Ff1 => _layout == AsrTensorLayout.Nvidia ? "feed_forward1" : "ff1";
    public string Ff2 => _layout == AsrTensorLayout.Nvidia ? "feed_forward2" : "ff2";

    public string NormFf1 => _layout == AsrTensorLayout.Nvidia ? "norm_feed_forward1" : "norm_ff1";
    public string NormAttn => _layout == AsrTensorLayout.Nvidia ? "norm_self_att" : "norm_attn";
    public string NormFf2 => _layout == AsrTensorLayout.Nvidia ? "norm_feed_forward2" : "norm_ff2";
    public string NormConv => "norm_conv";
    public string NormOut => "norm_out";

    public string Embed => _layout switch
    {
        AsrTensorLayout.Nvidia => "decoder.prediction.embed.weight",
        AsrTensorLayout.ParakeetHandy => "pred.embed.weight",
        _ => "decoder.embed.weight",
    };

    /// <summary>transcribe.cpp GGUFs store one combined LSTM bias.</summary>
    public bool SingleLstmBias => _layout == AsrTensorLayout.ParakeetHandy;

    public string LstmSingleBias(int layer) => $"pred.lstm.{layer}.bias";

    public string LstmWih(int layer) => _layout switch
    {
        AsrTensorLayout.Nvidia => $"decoder.prediction.dec_rnn.lstm.ih_l{layer}.weight",
        AsrTensorLayout.ParakeetHandy => $"pred.lstm.{layer}.Wx",
        _ => $"decoder.lstm.{layer}.w_ih",
    };

    public string LstmWhh(int layer) => _layout switch
    {
        AsrTensorLayout.Nvidia => $"decoder.prediction.dec_rnn.lstm.hh_l{layer}.weight",
        AsrTensorLayout.ParakeetHandy => $"pred.lstm.{layer}.Wh",
        _ => $"decoder.lstm.{layer}.w_hh",
    };

    public string LstmBih(int layer) => _layout == AsrTensorLayout.Nvidia
        ? $"decoder.prediction.dec_rnn.lstm.ih_l{layer}.bias"
        : $"decoder.lstm.{layer}.b_ih";

    public string LstmBhh(int layer) => _layout == AsrTensorLayout.Nvidia
        ? $"decoder.prediction.dec_rnn.lstm.hh_l{layer}.bias"
        : $"decoder.lstm.{layer}.b_hh";

    public string JointEncWeight => "joint.enc.weight";
    public string JointEncBias => "joint.enc.bias";
    public string JointPredWeight => "joint.pred.weight";
    public string JointPredBias => "joint.pred.bias";

    public string JointOutWeight => _layout == AsrTensorLayout.Nvidia
        ? "joint.joint_net.2.weight"
        : "joint.out.weight";

    public string JointOutBias => _layout == AsrTensorLayout.Nvidia
        ? "joint.joint_net.2.bias"
        : "joint.out.bias";

    /// <summary>CTC head weight; the transcribe.cpp parakeet files nest it under head.</summary>
    public string CtcWeight =>
        _layout == AsrTensorLayout.ParakeetHandy ? "head.ctc.weight" : "ctc.weight";

    public string CtcBias =>
        _layout == AsrTensorLayout.ParakeetHandy ? "head.ctc.bias" : "ctc.bias";
}
