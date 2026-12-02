# Run Frozen GNN SCST using the shared SCST suite implementation.
# Examples:
# .\launchers\Run_GRSF_SCST_Frozen_3Seeds.ps1 -Variants A11 -Seeds 49
# .\launchers\Run_GRSF_SCST_Frozen_3Seeds.ps1 -Pilot
# Rerun the same command to resume from last.pt or skip completed runs.
[CmdletBinding()]
param(
    [switch]$Pilot,
    [ValidateSet('A10','A11','B1','B2','B3')]
    [string[]]$Variants = @('A10','A11','B1','B2','B3'),
    [ValidateSet(49,206,1404)]
    [int[]]$Seeds = @(49,206,1404),
    [string]$CeRoot = 'runs/suite_frozen_predicate_ep5_ce40_pat10_all',
    [ValidateSet('best_val_ce.pt','best_val_cider.pt')]
    [string]$CheckpointName = 'best_val_cider.pt',
    [string]$OutputRoot = '',
    [ValidateRange(1,1000)][int]$Epochs = 5,
    [ValidateRange(0,1000)][int]$Patience = 2,
    [ValidateRange(0.0000000001,1.0)][double]$LearningRate = 0.00001,
    [ValidateRange(1,1024)][int]$BatchSize = 8,
    [ValidateRange(1,1024)][int]$Accumulation = 2,
    [ValidateRange(0,128)][int]$Workers = 2,
    [ValidateRange(0.0,1000.0)][double]$CeAnchor = 1.0,
    [string]$TrainGraph = '',
    [string]$ValGraph = '',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'Run_GRSF_SCST_EndToEnd_3Seeds.ps1'
if (-not (Test-Path -LiteralPath $launcher -PathType Leaf)) {
    throw "Missing shared SCST launcher: $launcher"
}
& $launcher -Frozen @PSBoundParameters
