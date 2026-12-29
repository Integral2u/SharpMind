namespace SharpMind.Model;

public class F16KVCacherBuilder : IKVCacheBuilder
{
    public IKVCache CreateKVCache(int batchSize, int numKvHeads, int maxSeqLen, int headDim)
        => new F16KVCache(batchSize, numKvHeads, maxSeqLen, headDim);
}
