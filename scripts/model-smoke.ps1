#!/usr/bin/env pwsh
# Runs the local speech/text smoke checks in tools/ModelSmoke.
#
# Point SHARPMIND_MODELS and SHARPMIND_AUDIO at your model and clip folders
# (or pass -Models/-Audio), then run this script. Nothing here is part of the
# unit-test gate; it needs the real GGUF files.

param(
    [string]$Manifest,
    [string]$Models = $env:SHARPMIND_MODELS,
    [string]$Audio = $env:SHARPMIND_AUDIO,
    [string]$Artifacts,
    [string[]]$Filter,
    [string]$Json,
    [switch]$Bench,
    [switch]$List,
    [switch]$Verbose,
    [switch]$NoBuild
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$project = Join-Path $root 'tools\ModelSmoke'

if (-not $NoBuild) {
    dotnet build $project -c Release --nologo | Out-Host
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$arguments = @()
if ($Manifest) { $arguments += @('--manifest', $Manifest) }
if ($Models) { $arguments += @('--models', $Models) }
if ($Audio) { $arguments += @('--audio', $Audio) }
if ($Artifacts) { $arguments += @('--artifacts', $Artifacts) }
if ($Json) { $arguments += @('--json', $Json) }
if ($Bench) { $arguments += '--bench' }
if ($List) { $arguments += '--list' }
if ($Verbose) { $arguments += '--verbose' }
foreach ($item in $Filter) { $arguments += @('--filter', $item) }

dotnet run --project $project -c Release --no-build -- @arguments
exit $LASTEXITCODE
