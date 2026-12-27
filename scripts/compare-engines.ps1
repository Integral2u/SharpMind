#!/usr/bin/env powershell
# Compares SharpMind, llama.cpp and dotLLM on the same local GGUF model files.
# The decode window is greedy, CPU-only and thread-capped; runs are interleaved
# and rotated across engines so host/thermal drift does not favour one engine.

param(
    [string[]]$Engines = @('SharpMind', 'llama.cpp', 'dotLLM'),
    [string[]]$Models = @(),
    [switch]$Extended,
    [switch]$Coverage,
    [string]$ModelsDir = 'C:\Users\tarra\SharpMind\Models',
    [string]$Prompt = 'The capital of France is',
    [int]$Threads = 4,
    [int]$WarmupTokens = 16,
    [int]$MeasureTokens = 64,
    [int]$Reps = 3,
    [string]$SharpMindProbe = '',
    [string]$LlamaBench = 'C:\llama\llama-bench.exe',
    [string]$DotLlm = '',
    [string]$OutputDir = ''
)

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($SharpMindProbe)) {
    $SharpMindProbe = Join-Path $repoRoot 'tools\GgufSmokeProbe\bin\Release\net10.0\GgufSmokeProbe.dll'
}
if ([string]::IsNullOrWhiteSpace($DotLlm)) {
    $DotLlm = Join-Path $env:USERPROFILE '.dotnet\tools\dotllm.exe'
}
if ([string]::IsNullOrWhiteSpace($OutputDir)) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
    $OutputDir = Join-Path $repoRoot ('artifacts\engine-compare\' + $stamp)
}
if (-not (Test-Path $OutputDir)) { New-Item -ItemType Directory -Path $OutputDir -Force | Out-Null }

# Fair suite: every model here must load in all requested engines. Models that
# not every engine supports live in the coverage list and are never ranked.
$fairModels = @(
    @{ Name = 'SmolLM2-135M-Q4_K_M'; File = 'SmolLM2-135M-Instruct.Q4_K_M.gguf' },
    @{ Name = 'qwen2-0.5B-Q4_K_M'; File = 'qwen2-0_5b-instruct-q4_k_m.gguf' },
    @{ Name = 'qwen2-0.5B-Q8_0'; File = 'qwen2-0_5b-instruct-q8_0.gguf' },
    @{ Name = 'qwen2.5-0.5B-Q8_0'; File = 'qwen2.5-0.5b-instruct-q8_0.gguf' },
    @{ Name = 'Qwen3-0.6B-Q8_0'; File = 'Qwen3-0.6B-Q8_0.gguf' },
    @{ Name = 'TinyLlama-1.1B-Q4_K_M'; File = 'TinyLlama-1.1B-Chat-v1.0.Q4_K_M.gguf' },
    @{ Name = 'Llama-3.2-1B-Q4_K_M'; File = 'Llama-3.2-1B-Instruct-Q4_K_M.gguf' },
    @{ Name = 'Llama-3.2-1B-Q8_0'; File = 'Llama-3.2-1B-Instruct-Q8_0.gguf' },
    @{ Name = 'DeepSeek-R1-1.5B-Q8_0'; File = 'DeepSeek-R1-Distill-Qwen-1.5B-Q8_0.gguf' },
    @{ Name = 'Phi-3-mini-Q4'; File = 'Phi-3-mini-4k-instruct-q4.gguf' },
    @{ Name = 'Qwen2.5-1.5B-Q8_0'; File = 'qwen2.5-1.5b-instruct-q8_0.gguf' },
    @{ Name = 'Qwen2.5-1.5B-F16'; File = 'Qwen2.5-1.5B-Instruct-f16.gguf' },
    @{ Name = 'Qwen2.5-3B-Q4_K_M'; File = 'qwen2.5-3b-instruct-q4_k_m.gguf' }
)
$extendedModels = @(
    @{ Name = 'Qwen2.5-Coder-3B-Q4_K_M'; File = 'qwen2.5-coder-3b-instruct-q4_k_m.gguf' },
    @{ Name = 'Qwen3-0.6B-Q4_K_M'; File = 'Qwen3-0.6B-Q4_K_M.gguf' },
    @{ Name = 'Ministral-3B-Q8_0'; File = 'Ministral-3-3B-Instruct-2512-Q8_0.gguf' }
)
# Not supported by dotLLM; run only for engine-coverage reporting (-Coverage).
$coverageModels = @(
    @{ Name = 'gemma-3-270m-Q8_0'; File = 'gemma-3-270m-it-Q8_0.gguf'; CoverageOnly = $true },
    @{ Name = 'Qwen3.5-2B-Q4_K_M'; File = 'Qwen3.5-2B-Q4_K_M.gguf'; CoverageOnly = $true }
)

$defaultModels = @($fairModels)
if ($Extended) { $defaultModels += $extendedModels }
if ($Coverage) { $defaultModels += $coverageModels }
if ($Models.Count -gt 0) {
    $allKnown = @($fairModels) + @($extendedModels) + @($coverageModels)
    $selected = @()
    foreach ($item in $Models) {
        foreach ($rawName in $item.Split(',')) {
            $m = $rawName.Trim()
            if ($m.Length -eq 0) { continue }
            $found = $allKnown | Where-Object { $_.Name -eq $m -or $_.File -eq $m } | Select-Object -First 1
            if ($null -eq $found) {
                $file = $m
                if (-not (Test-Path (Join-Path $ModelsDir $file)) -and (Test-Path (Join-Path $ModelsDir ($file + '.gguf')))) {
                    $file = $file + '.gguf'
                }
                $selected += @{ Name = [IO.Path]::GetFileNameWithoutExtension($m); File = $file }
            } else {
                $selected += $found
            }
        }
    }
    $defaultModels = $selected
}

function Invoke-Tool {
    param(
        [string]$Exe,
        [string[]]$Arguments,
        [string]$WorkingDirectory = $repoRoot
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $psi.WorkingDirectory = $WorkingDirectory
    $quoted = @()
    foreach ($a in $Arguments) {
        if ($a -match '[\s"]') {
            $quoted += ('"' + ($a -replace '"', '\"') + '"')
        } else {
            $quoted += $a
        }
    }
    $psi.Arguments = ($quoted -join ' ')
    $p = New-Object System.Diagnostics.Process
    $p.StartInfo = $psi
    [void]$p.Start()
    $outTask = $p.StandardOutput.ReadToEndAsync()
    $errTask = $p.StandardError.ReadToEndAsync()
    $p.WaitForExit()
    $stdout = $outTask.Result
    $stderr = $errTask.Result
    return @{ ExitCode = $p.ExitCode; Stdout = $stdout; Stderr = $stderr }
}

function Remove-Ansi {
    param([string]$Text)
    if ($null -eq $Text) { return '' }
    $esc = [char]27
    return ($Text -replace ([regex]::Escape([string]$esc) + '\[[0-9;]*[A-Za-z]'), '')
}

function Get-FirstErrorLine {
    param([string]$Stdout, [string]$Stderr)
    $combined = Remove-Ansi ($Stdout + "`n" + $Stderr)
    foreach ($line in ($combined -split "`r?`n")) {
        $t = $line.Trim()
        if ($t.Length -eq 0) { continue }
        if ($t -match '^(Error:|error:|Unsupported|UNSUPPORTED|Failed|FAILED|unknown|invalid)') {
            return $t
        }
    }
    foreach ($line in ($combined -split "`r?`n")) {
        $t = $line.Trim()
        if ($t.Length -gt 0) { return $t }
    }
    return 'no output'
}

function Run-SharpMind {
    param([string]$ModelPath, [int]$Warmup, [int]$Measure)
    $res = Invoke-Tool -Exe 'dotnet' -Arguments @(
        $SharpMindProbe, 'bench', $ModelPath, $Prompt,
        $Warmup.ToString(), $Measure.ToString(), 'full', 'resident', 'reps=1', 'ids'
    )
    $text = $res.Stdout
    $status = 'ok'
    $errorText = ''
    if ($res.ExitCode -ne 0 -or $text -match 'UNSUPPORTED|FAILED') {
        $status = if ($text -match 'UNSUPPORTED') { 'unsupported' } else { 'failed' }
        $errorText = Get-FirstErrorLine $res.Stdout $res.Stderr
        return [pscustomobject]@{ Engine = 'SharpMind'; Status = $status; Decode = $null; Text = ''; Error = $errorText; LoadMs = $null; PrefillTokS = $null }
    }
    $decode = $null
    $m = [regex]::Match($text, 'BENCH median\s+([0-9.]+)\s+tok/s')
    if ($m.Success) { $decode = [double]::Parse($m.Groups[1].Value, [Globalization.CultureInfo]::InvariantCulture) }
    $out = ''
    $mo = [regex]::Match($text, '(?m)^OUT:\s*(.*)$')
    if ($mo.Success) { $out = $mo.Groups[1].Value.Trim() }
    return [pscustomobject]@{ Engine = 'SharpMind'; Status = $status; Decode = $decode; Text = $out; Error = $errorText; LoadMs = $null; PrefillTokS = $null }
}

function Run-LlamaCpp {
    param([string]$ModelPath, [int]$Warmup, [int]$Measure)
    $res = Invoke-Tool -Exe $LlamaBench -Arguments @(
        '-m', $ModelPath, '-p', '0', '-n', $Measure.ToString(),
        '-r', '1', '-t', $Threads.ToString(), '-ngl', '0', '-o', 'json'
    )
    if ($res.ExitCode -ne 0) {
        $err = Get-FirstErrorLine $res.Stdout $res.Stderr
        $status = if ($err -match 'unsupported|architecture') { 'unsupported' } else { 'failed' }
        return [pscustomobject]@{ Engine = 'llama.cpp'; Status = $status; Decode = $null; Text = ''; Error = $err; LoadMs = $null; PrefillTokS = $null }
    }
    $jsonStart = $res.Stdout.IndexOf('[')
    if ($jsonStart -lt 0 -or $jsonStart -ge ($res.Stdout.Length - 1)) {
        $jsonStart = $res.Stdout.IndexOf('{')
    }
    if ($jsonStart -lt 0) {
        return [pscustomobject]@{ Engine = 'llama.cpp'; Status = 'failed'; Decode = $null; Text = ''; Error = (Get-FirstErrorLine $res.Stdout $res.Stderr); LoadMs = $null; PrefillTokS = $null }
    }
    $json = $res.Stdout.Substring($jsonStart)
    try {
        $parsed = $json | ConvertFrom-Json
        $rows = @($parsed)
        $row = $rows | Where-Object { $_.n_prompt -eq 0 -and $_.n_gen -eq $Measure } | Select-Object -First 1
        if ($null -eq $row) { $row = $rows[-1] }
        $decode = [double]$row.avg_ts
        return [pscustomobject]@{ Engine = 'llama.cpp'; Status = 'ok'; Decode = $decode; Text = ''; Error = ''; LoadMs = $null; PrefillTokS = $null }
    } catch {
        return [pscustomobject]@{ Engine = 'llama.cpp'; Status = 'failed'; Decode = $null; Text = ''; Error = ('JSON parse failed: ' + $_.Exception.Message); LoadMs = $null; PrefillTokS = $null }
    }
}

function Run-DotLlm {
    param([string]$ModelPath, [int]$Warmup, [int]$Measure)
    $res = Invoke-Tool -Exe $DotLlm -Arguments @(
        'run', $ModelPath, '-p', $Prompt, '-n', $Measure.ToString(),
        '-t', '0', '--repeat-penalty', '1', '--threads', $Threads.ToString(),
        '--device', 'cpu', '--cache-type-k', 'f32', '--cache-type-v', 'f32', '--json'
    )
    $raw = Remove-Ansi $res.Stdout
    if ($res.ExitCode -ne 0 -or $raw -notmatch '\{') {
        $err = Get-FirstErrorLine $res.Stdout $res.Stderr
        $status = if ($err -match 'Unsupported GGUF architecture|architecture') { 'unsupported' } else { 'failed' }
        return [pscustomobject]@{ Engine = 'dotLLM'; Status = $status; Decode = $null; Text = ''; Error = $err; LoadMs = $null; PrefillTokS = $null }
    }
    $start = $raw.IndexOf('{')
    try {
        $parsed = $raw.Substring($start) | ConvertFrom-Json
        $decode = $null
        $load = $null
        $prefill = $null
        $generated = $null
        if ($null -ne $parsed.timings) {
            if ($null -ne $parsed.timings.decode_tok_s) { $decode = [double]$parsed.timings.decode_tok_s }
            if ($null -ne $parsed.timings.load_ms) { $load = [double]$parsed.timings.load_ms }
            if ($null -ne $parsed.timings.prefill_tok_s) { $prefill = [double]$parsed.timings.prefill_tok_s }
        }
        if ($null -ne $parsed.usage) { $generated = $parsed.usage.generated_tokens }
        if ($null -eq $decode -or $decode -le 0 -or $null -eq $generated -or $generated -le 0) {
            return [pscustomobject]@{ Engine = 'dotLLM'; Status = 'empty'; Decode = $null; Text = ''; Error = ('model stopped before decoding (generated_tokens=' + $generated + ')'); LoadMs = $load; PrefillTokS = $prefill }
        }
        $text = ''
        if ($null -ne $parsed.text) { $text = [string]$parsed.text }
        return [pscustomobject]@{ Engine = 'dotLLM'; Status = 'ok'; Decode = $decode; Text = $text; Error = ''; LoadMs = $load; PrefillTokS = $prefill }
    } catch {
        return [pscustomobject]@{ Engine = 'dotLLM'; Status = 'failed'; Decode = $null; Text = ''; Error = ('JSON parse failed: ' + $_.Exception.Message); LoadMs = $null; PrefillTokS = $null }
    }
}

function Invoke-Engine {
    param([string]$Engine, [string]$ModelPath, [int]$Warmup, [int]$Measure)
    switch ($Engine) {
        'SharpMind' { return Run-SharpMind -ModelPath $ModelPath -Warmup $Warmup -Measure $Measure }
        'llama.cpp' { return Run-LlamaCpp -ModelPath $ModelPath -Warmup $Warmup -Measure $Measure }
        'dotLLM' { return Run-DotLlm -ModelPath $ModelPath -Warmup $Warmup -Measure $Measure }
        default { throw "Unknown engine '$Engine'" }
    }
}

function Get-Median {
    param([double[]]$Values)
    if ($null -eq $Values -or $Values.Count -eq 0) { return $null }
    $sorted = @($Values | Sort-Object)
    $n = $sorted.Count
    if ($n % 2 -eq 1) { return [double]$sorted[($n - 1) / 2] }
    return ([double]$sorted[$n / 2 - 1] + [double]$sorted[$n / 2]) / 2.0
}

Write-Output ("=== Engine comparison ===")
Write-Output ("Host: {0} cores, {1}" -f $Threads, [Environment]::OSVersion.VersionString)
Write-Output ("Prompt: {0}" -f $Prompt)
Write-Output ("Warmup={0} measure={1} reps={2} threads={3}" -f $WarmupTokens, $MeasureTokens, $Reps, $Threads)
$gitSha = ''
try { $gitSha = (& git -C $repoRoot rev-parse --short HEAD 2>$null) } catch { }
if ($gitSha) { Write-Output ("SharpMind git: {0}" -f $gitSha) }
if (Test-Path $LlamaBench) { Write-Output ("llama.cpp: {0}" -f $LlamaBench) }
if (Test-Path $DotLlm) { Write-Output ("dotLLM: {0}" -f $DotLlm) }
Write-Output ("Output: {0}" -f $OutputDir)

$rawRows = New-Object System.Collections.Generic.List[object]
$summaryRows = New-Object System.Collections.Generic.List[object]

foreach ($model in $defaultModels) {
    $modelPath = Join-Path $ModelsDir $model.File
    if (-not (Test-Path $modelPath)) {
        Write-Output ("SKIP {0}: file not found: {1}" -f $model.Name, $modelPath)
        continue
    }
    $fileInfo = Get-Item $modelPath
    Write-Output ("`n--- {0} ({1:N2} GB) ---" -f $model.Name, ($fileInfo.Length / 1GB))

    $available = @($Engines)
    $valuesByEngine = @{}
    $lastByEngine = @{}
    $failed = @{}
    foreach ($engine in $available) { $valuesByEngine[$engine] = @(); $lastByEngine[$engine] = $null }

    for ($round = 0; $round -lt $Reps; $round++) {
        for ($i = 0; $i -lt $available.Count; $i++) {
            $engine = $available[($i + $round) % $available.Count]
            if ($failed.ContainsKey($engine)) { continue }
            $r = Invoke-Engine -Engine $engine -ModelPath $modelPath -Warmup $WarmupTokens -Measure $MeasureTokens
            $rawRows.Add([pscustomobject]@{
                Model = $model.Name; Engine = $engine; Round = $round + 1; Status = $r.Status;
                DecodeTokS = $r.Decode; LoadMs = $r.LoadMs; PrefillTokS = $r.PrefillTokS;
                Error = $r.Error; Text = $r.Text
            })
            $lastByEngine[$engine] = $r
            if ($r.Status -eq 'ok' -and $null -ne $r.Decode) {
                $valuesByEngine[$engine] += [double]$r.Decode
                Write-Output ("  round {0} {1,-10} {2,7:F2} tok/s" -f ($round + 1), $engine, $r.Decode)
            } else {
                Write-Output ("  round {0} {1,-10} {2}: {3}" -f ($round + 1), $engine, $r.Status, $r.Error)
                if ($round -eq 0) { $failed[$engine] = $true }
            }
        }
    }

    $allEnginesOk = $true
    foreach ($engine in $available) {
        if ($valuesByEngine[$engine].Count -eq 0) { $allEnginesOk = $false }
    }
    $isCoverageOnly = ($model.ContainsKey('CoverageOnly') -and $model.CoverageOnly)
    $comparable = ($allEnginesOk -and -not $isCoverageOnly)

    foreach ($engine in $available) {
        $vals = [double[]]@($valuesByEngine[$engine])
        $median = Get-Median $vals
        $min = $null; $max = $null
        if ($vals.Count -gt 0) {
            $min = ($vals | Measure-Object -Minimum).Minimum
            $max = ($vals | Measure-Object -Maximum).Maximum
        }
        $last = $lastByEngine[$engine]
        $status = 'failed'
        if ($vals.Count -gt 0) { $status = 'ok' }
        elseif ($null -ne $last -and $last.Status -eq 'unsupported') { $status = 'unsupported' }
        elseif ($null -ne $last -and $last.Status -eq 'empty') { $status = 'empty' }
        $summaryRows.Add([pscustomobject]@{
            Model = $model.Name; Engine = $engine; Status = $status; Comparable = $comparable;
            MedianTokS = $median; MinTokS = $min; MaxTokS = $max; Runs = $vals.Count;
            LoadMs = if ($null -ne $last) { $last.LoadMs } else { $null };
            PrefillTokS = if ($null -ne $last) { $last.PrefillTokS } else { $null };
            Error = if ($null -ne $last) { $last.Error } else { '' };
            Text = if ($null -ne $last) { $last.Text } else { '' }
        })
    }
}

$rawCsv = Join-Path $OutputDir 'raw.csv'
$summaryCsv = Join-Path $OutputDir 'summary.csv'
$markdownPath = Join-Path $OutputDir 'summary.md'
$rawRows | Export-Csv -Path $rawCsv -NoTypeInformation
$summaryRows | Select-Object Model,Engine,Status,Comparable,MedianTokS,MinTokS,MaxTokS,Runs,LoadMs,PrefillTokS,Error,Text |
    Export-Csv -Path $summaryCsv -NoTypeInformation

function Add-ComparisonTable {
    param(
        [System.Collections.Generic.List[string]]$Lines,
        [object[]]$ModelsToWrite,
        [bool]$WithRatios
    )
    if ($WithRatios) {
        $Lines.Add('| Model | Engine | Status | Decode tok/s (median) | Range | vs llama.cpp | Runs |')
        $Lines.Add('|---|---|---|---:|---|---:|---:|')
    } else {
        $Lines.Add('| Model | Engine | Status | Decode tok/s (median) | Range / reason | Runs |')
        $Lines.Add('|---|---|---|---:|---|---:|')
    }
    foreach ($model in $ModelsToWrite) {
        $rows = @($summaryRows | Where-Object { $_.Model -eq $model.Name })
        if ($rows.Count -eq 0) { continue }
        $llama = $rows | Where-Object { $_.Engine -eq 'llama.cpp' -and $null -ne $_.MedianTokS -and $_.MedianTokS -gt 0 } | Select-Object -First 1
        foreach ($row in $rows) {
            $medianText = '-'
            $rangeText = $row.Error
            $ratioText = ''
            if ($null -ne $row.MedianTokS) {
                $medianText = ('{0:F2}' -f [double]$row.MedianTokS)
                $rangeText = ('{0:F2} - {1:F2}' -f [double]$row.MinTokS, [double]$row.MaxTokS)
                if ($WithRatios) {
                    if ($null -ne $llama -and $row.Engine -ne 'llama.cpp') {
                        $ratioText = ('{0:P0}' -f ([double]$row.MedianTokS / [double]$llama.MedianTokS))
                    } elseif ($row.Engine -eq 'llama.cpp') {
                        $ratioText = '100%'
                    }
                }
            }
            if ($WithRatios) {
                $Lines.Add(('| {0} | {1} | {2} | {3} | {4} | {5} | {6} |' -f $model.Name, $row.Engine, $row.Status, $medianText, $rangeText, $ratioText, $row.Runs))
            } else {
                $Lines.Add(('| {0} | {1} | {2} | {3} | {4} | {5} |' -f $model.Name, $row.Engine, $row.Status, $medianText, $rangeText, $row.Runs))
            }
        }
    }
}

$md = New-Object System.Collections.Generic.List[string]
$md.Add('# Engine comparison')
$md.Add('')
$md.Add(('- Host: {0} logical cores, {1}' -f $Threads, [Environment]::OSVersion.VersionString))
$md.Add(('- Prompt: `{0}`' -f $Prompt))
$md.Add(('- Warmup {0}, measure {1}, reps {2}, threads {3}, CPU only' -f $WarmupTokens, $MeasureTokens, $Reps, $Threads))
$md.Add('- Warmup applies to SharpMind; llama-bench uses its built-in warmup, dotLLM reports its own decode timing')
$md.Add('- Config: SharpMind full resident + f32 KV; llama.cpp `llama-bench` default f16 KV, 0 GPU layers; dotLLM f32 KV')
if ($gitSha) { $md.Add(('- SharpMind git: `{0}`' -f $gitSha)) }
$md.Add('')

$fairModelsRun = @()
$otherModelsRun = @()
foreach ($model in $defaultModels) {
    $rows = @($summaryRows | Where-Object { $_.Model -eq $model.Name })
    if ($rows.Count -eq 0) { continue }
    $isFair = $true
    foreach ($row in $rows) { if (-not $row.Comparable) { $isFair = $false } }
    if ($isFair) { $fairModelsRun += $model } else { $otherModelsRun += $model }
}

$md.Add('## Fair comparison (all requested engines loaded)')
$md.Add('')
if ($fairModelsRun.Count -eq 0) {
    $md.Add('_No models were comparable across every engine._')
} else {
    Add-ComparisonTable -Lines $md -ModelsToWrite $fairModelsRun -WithRatios $true
}
if ($otherModelsRun.Count -gt 0) {
    $md.Add('')
    $md.Add('## Coverage / not comparable (excluded from fair ratios)')
    $md.Add('')
    Add-ComparisonTable -Lines $md -ModelsToWrite $otherModelsRun -WithRatios $false
}

$md | Set-Content -Path $markdownPath -Encoding UTF8
Write-Output ''
$md | ForEach-Object { Write-Output $_ }
Write-Output ''
Write-Output ("Saved raw: {0}" -f $rawCsv)
Write-Output ("Saved summary: {0}" -f $summaryCsv)
Write-Output ("Saved markdown: {0}" -f $markdownPath)
