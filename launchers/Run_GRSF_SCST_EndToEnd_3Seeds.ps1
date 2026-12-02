# RGRSF SCST suite for Joint or Frozen GNN.
# Examples:
# .\Run_GRSF_SCST_EndToEnd_3Seeds.ps1 -Pilot
# .\Run_GRSF_SCST_EndToEnd_3Seeds.ps1
# Rerun the same command to resume interrupted SCST training.
[CmdletBinding()]
param(
    [switch]$Pilot,
    [switch]$Frozen,
    [ValidateSet('A00','A01','A10','A11','B0','B1','B2','B3')]
    [string[]]$Variants = @('A00','A01','A10','A11','B0','B1','B2','B3'),
    [ValidateSet(49,206,1404)]
    [int[]]$Seeds = @(49,206,1404),
    [string]$CeRoot = 'runs/suite_onecaption_ep40_pat10',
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
$explicitAnchor = $PSBoundParameters.ContainsKey('CeAnchor')
$trainerName = 'train_grsf_scst.py'
$family = 'e2e'
if ($Frozen) {
    $trainerName = 'train_grsf_scst_frozen.py'
    $family = 'frozen'
    if (-not $PSBoundParameters.ContainsKey('CeRoot')) {
        $CeRoot = 'runs/suite_frozen_predicate_ep5_ce40_pat10_all'
    }
    if (-not $PSBoundParameters.ContainsKey('Variants')) {
        $Variants = @('A10','A11','B1','B2','B3')
    }
    if (@($Variants | Where-Object { $_ -notin @('A10','A11','B1','B2','B3') }).Count -gt 0) {
        throw 'Select a Frozen CE variant (A10, A11, B1, B2, or B3).'
    }
}
$trainer = Join-Path (Split-Path -Parent $PSScriptRoot) $trainerName
if (-not (Test-Path -LiteralPath $trainer -PathType Leaf)) {
    throw "Missing trainer: $trainer"
}
if ($Pilot) {
    $Variants = @('A11')
    $Seeds = @(49)
    $Epochs = 1
}
if ([string]::IsNullOrWhiteSpace($OutputRoot)) {
    $checkpointTag = if ($CheckpointName -eq 'best_val_ce.pt') { 'bestce' } else { 'bestcider' }
    $OutputRoot = "runs/scst_${family}_from_${checkpointTag}_ep${Epochs}_pat${Patience}"
    if ($Pilot) { $OutputRoot += '_pilot' }
}
Push-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try {
    $helpText = (& $Python $trainer --help 2>&1 | Out-String)
    if ($LASTEXITCODE -ne 0) { throw "Trainer help failed: $helpText" }
    $anchorSupported = $helpText.Contains('--ce-anchor')
    if ($explicitAnchor -and -not $anchorSupported) {
        throw 'This trainer does not support --ce-anchor. Check the installed SCST version.'
    }
    Write-Host "CE checkpoint selection: $CheckpointName"
    Write-Host "SCST output: $OutputRoot"
    if ($anchorSupported) { Write-Host "CE anchor: $CeAnchor" }
    else { Write-Host 'CE anchor follows the installed trainer implementation.' }
    foreach ($variant in $Variants) {
        foreach ($seed in $Seeds) {
            $tag = "${variant}_seed${seed}"
            $ce = Join-Path $CeRoot "$tag/$CheckpointName"
            $run = Join-Path $OutputRoot $tag
            $done = Join-Path $run 'completed.txt'
            $best = Join-Path $run 'best_val_cider.pt'
            $last = Join-Path $run 'last.pt'
            if ((Test-Path -LiteralPath $done -PathType Leaf) -and
                (Test-Path -LiteralPath $best -PathType Leaf)) {
                Write-Host "Completed, skipping $tag"
                continue
            }
            if (-not (Test-Path -LiteralPath $ce -PathType Leaf)) {
                throw "Missing CE checkpoint: $ce"
            }
            $trainArgs = @(
                $trainer, '--ce-checkpoint', $ce,
                '--run-dir', $run,
                '--epochs', "$Epochs", '--patience', "$Patience",
                '--lr', $LearningRate.ToString('R', [Globalization.CultureInfo]::InvariantCulture),
                '--batch-size', "$BatchSize", '--accumulation', "$Accumulation",
                '--workers', "$Workers", '--device', 'cuda'
            )
            if ($TrainGraph) { $trainArgs += @('--train-graph',$TrainGraph) }
            if ($ValGraph) { $trainArgs += @('--val-graph',$ValGraph) }
            if ($anchorSupported) {
                $trainArgs += @('--ce-anchor', $CeAnchor.ToString('R', [Globalization.CultureInfo]::InvariantCulture))
            }
            if ($Pilot) { $trainArgs += @('--max-images', '128', '--val-max-images', '64') }
            if (Test-Path -LiteralPath $last -PathType Leaf) {
                $trainArgs += '--resume'
            }
            elseif (Test-Path -LiteralPath $run) {
                throw "Existing SCST directory lacks last.pt: $run"
            }
            Write-Host "Training $tag"
            & $Python @trainArgs
            if ($LASTEXITCODE -ne 0) { throw "SCST failed for $tag with exit code $LASTEXITCODE" }
            if (-not (Test-Path -LiteralPath $best -PathType Leaf)) {
                throw "Missing selected SCST checkpoint: $best"
            }
            Set-Content -LiteralPath $done -Value 'complete' -Encoding UTF8
        }
    }
    Write-Host 'All selected SCST runs completed.'
}
finally {
    Pop-Location
}
