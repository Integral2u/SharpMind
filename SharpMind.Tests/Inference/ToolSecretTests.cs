using System.Reflection;
using System.Text.Json.Nodes;
using SharpMind.Core;
using SharpMind.Inference.Agent;
using Xunit;

namespace SharpMind.Tests.Inference;

/// <summary>Fixture whose methods exercise host-supplied tool secrets.</summary>
public sealed class SecretProbeTools
{
    public static string? LastKey;
    public static string? LastSecond;

    public static void Reset()
    {
        LastKey = null;
        LastSecond = null;
    }

    [ToolDesc("Uses a host secret.")]
    public string Use([ToolDesc("Name.")] string name, [ToolSecret("svc.key")] string? key)
    {
        LastKey = key;
        return $"{name}:{key ?? "<null>"}";
    }

    [ToolDesc("Secret with a default.")]
    public string Defaulted([ToolSecret("svc.opt")] string? key = "fallback")
    {
        LastKey = key;
        return key ?? "<null>";
    }

    [ToolDesc("Secret parameter without its own description.")]
    public string Plain([ToolSecret("svc.plain")] string? key)
    {
        LastKey = key;
        return key ?? "<null>";
    }

    [ToolDesc("Non-nullable secret.")]
    public string Strict([ToolSecret("svc.strict")] string key)
    {
        LastKey = key;
        return key ?? "none";
    }

    [ToolDesc("Two parameters share one key.")]
    public string Shared(
        [ToolSecret("svc.shared")] string? first,
        [ToolSecret("svc.shared")] string? second)
    {
        LastKey = first;
        LastSecond = second;
        return $"{first ?? "<null>"}|{second ?? "<null>"}";
    }

    [ToolDesc("Wrong parameter type.")]
    public string Wrong([ToolDesc("Value.")][ToolSecret("svc.int")] int value) => value.ToString();

    [ToolDesc("Missing key name.")]
    public string Empty([ToolDesc("Value.")][ToolSecret("")] string? value) => value ?? "";
}

public sealed class ToolSecretTests
{
    private static MethodInfo M(string name) => typeof(SecretProbeTools).GetMethod(name)!;

    private static JsonObject Args(string json) => (JsonObject)JsonNode.Parse(json)!;

    private static AgentBuilder Builder()
    {
        SecretProbeTools.Reset();
        var builder = new AgentBuilder("Secret");
        builder.WithTools(new SecretProbeTools());
        return builder;
    }

    private static JsonObject Definition(AgentBuilder builder, string name) =>
        builder.ToolDefinitions.OfType<JsonObject>()
            .Single(d => d["name"]?.GetValue<string>() == name);

    private static Task<JsonObject> Call(AgentBuilder builder, string tool, string argsJson) =>
        builder.CallToolAsync(new JsonObject
        {
            ["tool"] = tool,
            ["arguments"] = Args(argsJson),
        });

    [Fact]
    public void SecretParameter_IsHiddenFromTheSchema()
    {
        JsonObject definition = Definition(Builder(), nameof(SecretProbeTools.Use));
        JsonObject properties = definition["parameters"]!["properties"]!.AsObject();
        var required = definition["parameters"]!["required"]!.AsArray()
            .Select(node => node!.GetValue<string>())
            .ToList();

        Assert.False(properties.ContainsKey("key"));
        Assert.DoesNotContain("key", required);
        Assert.True(properties.ContainsKey("name"));
        Assert.Contains("name", required);
    }

    [Fact]
    public void SecretParameter_DoesNotNeedItsOwnToolDesc()
    {
        AgentBuilder builder = Builder();

        Assert.Contains(nameof(SecretProbeTools.Plain), builder.RegisteredToolNames);
    }

    [Fact]
    public void Definitions_DoNotCarrySecretMetadata()
    {
        string json = Builder().ToolDefinitions.ToJsonString();

        Assert.DoesNotContain("svc.key", json);
        Assert.DoesNotContain("x-sharpmind", json, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task Resolver_InjectsTheValue()
    {
        AgentBuilder builder = Builder();
        builder.ToolSecretResolver = key => key == "svc.key" ? "s3cret" : null;

        JsonObject result = await Call(builder, nameof(SecretProbeTools.Use), """{"name":"x"}""");

        Assert.Equal("success", result["status"]!.GetValue<string>());
        Assert.Equal("x:s3cret", result["data"]!.GetValue<string>());
        Assert.Equal("s3cret", SecretProbeTools.LastKey);
    }

    [Fact]
    public async Task NoResolver_PassesNull()
    {
        AgentBuilder builder = Builder();

        JsonObject result = await Call(builder, nameof(SecretProbeTools.Use), """{"name":"x"}""");

        Assert.Equal("x:<null>", result["data"]!.GetValue<string>());
        Assert.Null(SecretProbeTools.LastKey);
    }

    [Fact]
    public async Task ModelSuppliedSecret_IsIgnored()
    {
        AgentBuilder builder = Builder();

        JsonObject result = await Call(builder,
            nameof(SecretProbeTools.Use), """{"name":"x","key":"model-guess"}""");

        Assert.Equal("x:<null>", result["data"]!.GetValue<string>());
        Assert.Null(SecretProbeTools.LastKey);
        Assert.Contains("key", result["notes"]!.GetValue<string>());
    }

    [Fact]
    public async Task DeclaredDefault_IsUsedWhenUnresolved()
    {
        JsonObject result = await Call(Builder(), nameof(SecretProbeTools.Defaulted), "{}");

        Assert.Equal("fallback", result["data"]!.GetValue<string>());
        Assert.Equal("fallback", SecretProbeTools.LastKey);
    }

    [Fact]
    public async Task Resolver_OverridesTheDefault()
    {
        AgentBuilder builder = Builder();
        builder.ToolSecretResolver = key => key == "svc.opt" ? "real" : null;

        JsonObject result = await Call(builder, nameof(SecretProbeTools.Defaulted), "{}");

        Assert.Equal("real", result["data"]!.GetValue<string>());
    }

    [Fact]
    public async Task SharedKey_FeedsBothParameters()
    {
        AgentBuilder builder = Builder();
        builder.ToolSecretResolver = key => key == "svc.shared" ? "v" : null;

        JsonObject result = await Call(builder, nameof(SecretProbeTools.Shared), "{}");

        Assert.Equal("v|v", result["data"]!.GetValue<string>());
        Assert.Equal("v", SecretProbeTools.LastKey);
        Assert.Equal("v", SecretProbeTools.LastSecond);
    }

    [Fact]
    public async Task NonNullableSecret_IsCalledWithNullAndWarns()
    {
        AgentBuilder builder = Builder();

        Assert.Contains(builder.RegistrationWarnings, warning => warning.Contains("non-nullable"));
        JsonObject result = await Call(builder, nameof(SecretProbeTools.Strict), "{}");

        Assert.Equal("none", result["data"]!.GetValue<string>());
        Assert.Null(SecretProbeTools.LastKey);
    }

    [Fact]
    public void NonStringSecret_RejectsTheTool()
    {
        AgentBuilder builder = Builder();

        Assert.DoesNotContain(nameof(SecretProbeTools.Wrong), builder.RegisteredToolNames);
        Assert.Contains(builder.RegistrationWarnings, warning => warning.Contains("only string"));
    }

    [Fact]
    public void EmptyKey_RejectsTheTool()
    {
        AgentBuilder builder = Builder();

        Assert.DoesNotContain(nameof(SecretProbeTools.Empty), builder.RegisteredToolNames);
        Assert.Contains(builder.RegistrationWarnings, warning => warning.Contains("does not name a key"));
    }

    [Fact]
    public void BindArguments_InjectsWithoutTheCallPipeline()
    {
        object?[] bound = AgentBuilder.BindArguments(
            M(nameof(SecretProbeTools.Use)),
            Args("""{"name":"x"}"""),
            out _,
            secretResolver: key => key == "svc.key" ? "direct" : null);

        Assert.Equal("x", bound[0]);
        Assert.Equal("direct", bound[1]);
    }

    [Fact]
    public void BindArguments_ReportsModelSuppliedSecretAsIgnored()
    {
        AgentBuilder.BindArguments(
            M(nameof(SecretProbeTools.Use)),
            Args("""{"name":"x","key":"guess"}"""),
            out var ignored);

        Assert.Contains("key", ignored);
    }
}
