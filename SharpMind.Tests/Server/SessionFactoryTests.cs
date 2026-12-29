using System.Text.Json;
using SharpMind.Core;
using SharpMind.Inference;
using SharpMind.Model;
using SharpMind.Model.Config;
using SharpMind.Model.Format;
using SharpMind.Server;
using SharpMind.Server.Protocol;
using SharpMind.Tokenization;
using SharpMind.Tokenization.Vocab;
using SharpMind.Training;
using Xunit;

namespace SharpMind.Tests.Server;

/// <summary>
/// Guards the request -> session mapping. The server had no coverage here at all,
/// which is how it shipped answering prompts the caller never sent.
/// </summary>
public class SessionFactoryTests
{
    private const int ModelMaxSeqLen = 1024;

    private static LoadedModel MakeLoadedModel()
    {
        var cfg = new ModelConfig
        {
            VocabSize = 256, HiddenDim = 8, NumLayers = 1, NumHeads = 2,
            NumKvHeads = 2, FfnDim = 16, MaxSeqLen = ModelMaxSeqLen,
        };

        var tokens = new List<string>();
        for (int b = 0; b < 256; b++) tokens.Add(Vocabulary.ByteTokenString(b));
        var tokenizer = Tokenizer.FromGguf([.. tokens], merges: null, tokenTypes: null, bosId: -1, eosId: -1);

        var sharpConfig = SharpMindConfig.Gpt with { Hardware = HardwareTier.Scalar };
        var weights = ModelFactory.CreateForTraining(cfg, sharpConfig);
        WeightInitializer.InitializeRandomly(weights, 1234);
        var model = ModelFactory.CreateTrainingTransformer(weights, sharpConfig);

        return new LoadedModel
        {
            ModelId = "test-model",
            FilePath = "test-model.gguf",
            Model = model,
            Tokenizer = tokenizer,
            Meta = new ModelMetaData(),
        };
    }

    private static CreateChatCompletionRequest Request(int? maxTokens, string userText) => new()
    {
        Model = "test-model",
        MaxTokens = maxTokens,
        Messages = [new UserMessage { Content = userText }],
    };

    /// <summary>
    /// `max_tokens` is a GENERATION limit, not a context window. Feeding it into
    /// <see cref="IChatSession.MaxTokens"/> made <c>TrimToFitContext</c> compute
    /// <c>contextBudget = MaxTokens - MaxNewTokens = 0</c>, fall back to
    /// <c>MaxTokens / 2</c>, and cut the prompt to a handful of tokens — so every
    /// completion answered a prompt the caller never sent.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(16)]
    [InlineData(256)]
    public async Task CreateSession_KeepsFullContextWindow_RegardlessOfMaxTokens(int maxTokens)
    {
        using var loaded = MakeLoadedModel();
        var factory = new SessionFactory(new SharpMindServerOptions(), new PrefixCache(0));

        var (session, _, _) = await factory.CreateSessionAsync(loaded, Request(maxTokens, "hello"));

        int expected = ModelConfig.ComputeMaxCacheLength(loaded.Model.Config, null);

        Assert.Equal(maxTokens, session.MaxNewTokens);
        Assert.Equal(expected, session.MaxTokens);
    }

    /// <summary>
    /// The trim budget is <c>MaxTokens - MaxNewTokens</c>, so a prompt this long
    /// must still fit. Before the fix the budget was 8 tokens and the message was
    /// discarded entirely.
    /// </summary>
    [Fact]
    public async Task CreateSession_LeavesRoomForTheActualPrompt()
    {
        using var loaded = MakeLoadedModel();
        var factory = new SessionFactory(new SharpMindServerOptions(), new PrefixCache(0));

        // Byte tokenizer: one token per character.
        string userText = new('x', 400);
        var (session, lastUserMessage, _) = await factory.CreateSessionAsync(loaded, Request(16, userText));

        Assert.Equal(userText, lastUserMessage);
        Assert.True(
            session.MaxTokens - session.MaxNewTokens >= userText.Length,
            $"context budget {session.MaxTokens - session.MaxNewTokens} cannot hold a {userText.Length}-token prompt");
    }

    /// <summary>Omitting max_tokens must not change the context window either.</summary>
    [Fact]
    public async Task CreateSession_WithoutMaxTokens_UsesCacheLength()
    {
        using var loaded = MakeLoadedModel();
        var factory = new SessionFactory(new SharpMindServerOptions(), new PrefixCache(0));

        var (session, _, _) = await factory.CreateSessionAsync(loaded, Request(null, "hello"));

        Assert.Equal(ModelConfig.ComputeMaxCacheLength(loaded.Model.Config, null), session.MaxTokens);
    }

    // ── response_format → grammar ─────────────────────────────────────

    [Fact]
    public async Task CreateSession_WithOpenAiTools_RegistersSchemaAndReturnsCallsToClient()
    {
        using var loaded = MakeLoadedModel();
        var factory = new SessionFactory(new SharpMindServerOptions(), new PrefixCache(0));
        var request = Request(null, "What is the weather in Paris?");
        request.Tools =
        [
            Element("""
            {"type":"function","function":{"name":"get_weather","description":"Weather lookup",
             "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}
            """)
        ];

        var (session, _, continueFromHistory) = await factory.CreateSessionAsync(loaded, request);

        Assert.False(continueFromHistory);
        Assert.NotNull(session.ProcessToolRequest);
        Assert.NotNull(session.ToolDefinitionsJson);
        Assert.Contains("get_weather", session.ToolDefinitionsJson);
        Assert.Contains("get_weather", session.GetFormattedPrompt());
    }

    [Fact]
    public void ToChatHistory_PreservesAssistantToolCallsAndToolResults()
    {
        var messages = new List<ChatCompletionRequestMessage>
        {
            new AssistantMessage
            {
                Content = null,
                ToolCalls =
                [
                    new ChatCompletionToolCall
                    {
                        Id = "call_1",
                        Function = new ChatCompletionFunctionCall
                        {
                            Name = "get_weather",
                            Arguments = """{"city":"Paris"}"""
                        }
                    }
                ]
            },
            new ToolMessage { Content = """{"temp":20}""", ToolCallId = "call_1" }
        };

        var (_, history) = OpenAiMapper.ToChatHistory(messages);

        Assert.Equal(2, history.Count);
        Assert.Equal(SharpMind.Inference.Chat.ChatRole.Agent, history[0].Role);
        Assert.Contains("get_weather", history[0].Content);
        Assert.Contains("Paris", history[0].Content);
        Assert.Equal(SharpMind.Inference.Chat.ChatRole.Tool, history[1].Role);
        Assert.Equal("""{"temp":20}""", history[1].Content);
    }

    [Fact]
    public void ToResponse_ToolCalls_UsesToolCallsFinishReason()
    {
        var response = OpenAiMapper.ToResponse("id", 1, "model", "ignored", null,
        [
            new ChatCompletionToolCall
            {
                Id = "call_1",
                Function = new ChatCompletionFunctionCall { Name = "get_weather", Arguments = """{"city":"Paris"}""" }
            }
        ]);

        Assert.Equal("tool_calls", response.Choices[0].FinishReason);
        Assert.Null(response.Choices[0].Message.Content);
        Assert.Equal("get_weather", response.Choices[0].Message.ToolCalls![0].Function.Name);
    }

    private static JsonElement Element(string json)
    {
        using var doc = JsonDocument.Parse(json);
        return doc.RootElement.Clone();
    }

    /// <summary>
    /// response_format {type: json_object} constrains the completion to
    /// well-formed JSON by installing a GBNF grammar on the session.
    /// </summary>
    [Fact]
    public async Task CreateSession_JsonObjectResponseFormat_SetsGrammar()
    {
        using var loaded = MakeLoadedModel();
        var factory = new SessionFactory(new SharpMindServerOptions(), new PrefixCache(0));
        var request = Request(16, "pick a number");
        request.ResponseFormat = Element("""{"type":"json_object"}""");

        var (session, _, _) = await factory.CreateSessionAsync(loaded, request);

        Assert.NotNull(session.Grammar);
    }

    [Fact]
    public async Task CreateSession_JschSchemaResponseFormat_SetsGrammar()
    {
        using var loaded = MakeLoadedModel();
        var factory = new SessionFactory(new SharpMindServerOptions(), new PrefixCache(0));
        var request = Request(16, "describe a person");
        request.ResponseFormat = Element("""{"type":"json_schema","json_schema":{"schema":{"type":"object","properties":{"name":{"type":"string"}}}}}""");

        var (session, _, _) = await factory.CreateSessionAsync(loaded, request);

        Assert.NotNull(session.Grammar);
    }

    [Fact]
    public async Task CreateSession_NoResponseFormat_LeavesGrammarNull()
    {
        using var loaded = MakeLoadedModel();
        var factory = new SessionFactory(new SharpMindServerOptions(), new PrefixCache(0));

        var (session, _, _) = await factory.CreateSessionAsync(loaded, Request(null, "hello"));

        Assert.Null(session.Grammar);
    }

    [Fact]
    public void ResolvePromptLookupDraft_ServerDefaultAndRequestOverrides()
    {
        var defaults = new SharpMindServerOptions();
        Assert.Equal(0, defaults.ResolvePromptLookupDraft(null, null));
        Assert.Equal(6, defaults.ResolvePromptLookupDraft(true, null));
        Assert.Equal(0, defaults.ResolvePromptLookupDraft(false, 4));
        Assert.Equal(4, defaults.ResolvePromptLookupDraft(null, 4));
        Assert.Equal(GenerationConfig.MaxPromptLookupDraft, defaults.ResolvePromptLookupDraft(null, 99));
        Assert.Equal(0, defaults.ResolvePromptLookupDraft(null, 0));

        var configured = new SharpMindServerOptions { PromptLookupDraft = 8 };
        Assert.Equal(8, configured.ResolvePromptLookupDraft(null, null));
        Assert.Equal(8, configured.ResolvePromptLookupDraft(true, null));
        Assert.Equal(3, configured.ResolvePromptLookupDraft(null, 3));
        Assert.Equal(0, configured.ResolvePromptLookupDraft(false, null));
    }

    [Fact]
    public async Task CreateSession_PropagatesPromptLookupFromServerAndRequest()
    {
        using var loaded = MakeLoadedModel();
        var factory = new SessionFactory(
            new SharpMindServerOptions { PromptLookupDraft = 8 }, new PrefixCache(0));

        var (inherited, _, _) = await factory.CreateSessionAsync(loaded, Request(16, "hello"));
        Assert.Equal(8, inherited.PromptLookupDraft);

        var disabledRequest = Request(16, "hello");
        disabledRequest.PromptLookup = false;
        var (disabled, _, _) = await factory.CreateSessionAsync(loaded, disabledRequest);
        Assert.Equal(0, disabled.PromptLookupDraft);

        var overrideRequest = Request(16, "hello");
        overrideRequest.PromptLookup = true;
        overrideRequest.PromptLookupDraft = 3;
        var (overridden, _, _) = await factory.CreateSessionAsync(loaded, overrideRequest);
        Assert.Equal(3, overridden.PromptLookupDraft);
    }

    /// <summary>
    /// An unsupported response_format must surface as a schema exception so the
    /// HTTP layer can answer 400 (rather than failing silently mid-generation).
    /// </summary>
    [Fact]
    public async Task CreateSession_UnsupportedResponseFormat_Throws()
    {
        using var loaded = MakeLoadedModel();
        var factory = new SessionFactory(new SharpMindServerOptions(), new PrefixCache(0));
        var request = Request(16, "hello");
        request.ResponseFormat = Element("""{"type":"text"}""");

        await Assert.ThrowsAsync<SharpMind.Inference.Grammar.JsonSchemaException>(() => factory.CreateSessionAsync(loaded, request));
    }
}
