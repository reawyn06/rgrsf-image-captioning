<#
RGRSF report suite: eight A/B variants across seeds 49, 206 and 1404.
Train CE with 40 epochs/patience 10. Evaluate with beam 2, alpha 0.8, max tokens 31.
Pass -TrainGraph/-ValGraph/-TestGraph for rebuilt report-aligned graph caches.
Without explicit paths, the Python entrypoint requires one unambiguous complete cache.
B4 remains a compatibility alias for A10 and is excluded from the default suite.
#>
[CmdletBinding()]
param(
    [ValidateSet('Train','Evaluate','Both')][string]$Stage = 'Train',
    [ValidateSet('A00','A01','A10','A11','B0','B1','B2','B3','B4')]
    [string[]]$Variants = @('A00','A01','A10','A11','B0','B1','B2','B3'),
    [int[]]$Seeds = @(49,206,1404),
    [ValidateSet('val','test')][string]$Split = 'val',
    [ValidateSet('cider','core','full')][string]$Metrics = 'core',
    [switch]$Resume,
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [string]$SuiteDir = 'runs/suite_onecaption_ep40_pat10',
    [string]$ResultDir = 'results/suite_onecaption_ep40_pat10',
    [string]$EvalTag = '',
    [string]$TrainGraph = '',
    [string]$ValGraph = '',
    [string]$TestGraph = '',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath $Root).Path
if (-not (Test-Path (Join-Path $Root 'train_grsf.py'))) {
    throw 'Place this script inside GRSF, or pass -Root with the GRSF folder.'
}
Push-Location $Root
try {
    $variantsUnique = @($Variants | Select-Object -Unique)
    $seedsUnique = @($Seeds | Select-Object -Unique)
    if ($variantsUnique.Count -eq 0 -or $seedsUnique.Count -eq 0) { throw 'Empty variants or seeds.' }
    foreach ($seed in $seedsUnique) { if ($seed -lt 0) { throw 'Seed must be nonnegative.' } }
    if (-not [IO.Path]::IsPathRooted($SuiteDir)) { $SuiteDir = Join-Path $Root $SuiteDir }
    if (-not [IO.Path]::IsPathRooted($ResultDir)) { $ResultDir = Join-Path $Root $ResultDir }
    if ([string]::IsNullOrWhiteSpace($EvalTag)) { $EvalTag = "b2_lp08_$Metrics" }
    if ($EvalTag -notmatch '^[a-zA-Z0-9_-]+$') { throw 'EvalTag: use letters, numbers, underscore or hyphen.' }

    function Invoke-Grsf([string[]]$Arguments) {
        Write-Host ("`n>>> " + $Python + ' ' + ($Arguments -join ' ')) -ForegroundColor Cyan
        & $Python @Arguments
        if ($LASTEXITCODE -ne 0) { throw "Python failed with exit code $LASTEXITCODE. Stop before the next job." }
    }

    foreach ($variant in $variantsUnique) {
        foreach ($seed in $seedsUnique) {
            $tag = "${variant}_seed${seed}"
            $run = Join-Path $SuiteDir $tag
            if ($Stage -in @('Train','Both')) {
                $argsTrain = @(
                    'train_grsf.py','--root',$Root,
                    '--variant',$variant,'--seed',"$seed",
                    '--run-dir',$run,'--caption-policy','one-per-image',
                    '--epochs','40','--patience','10','--min-delta','0',
                    '--batch-size','8','--accumulation','2','--workers','2',
                    '--lr','0.0001','--scheduler','none','--schedule-epochs','40','--device','cuda'
                )
                if ($TrainGraph) { $argsTrain += @('--train-graph',$TrainGraph) }
                if ($ValGraph) { $argsTrain += @('--val-graph',$ValGraph) }
                $last = Join-Path $run 'last.pt'
                $best = Join-Path $run 'best_val_cider.pt'
                $marker = Join-Path $run 'completed.txt'
                $history = Join-Path $run 'history.jsonl'
                $finished = Test-Path -LiteralPath $marker -PathType Leaf
                if (-not $finished -and (Test-Path -LiteralPath $history -PathType Leaf)) {
                    $lastEpoch = Get-Content -LiteralPath $history -Tail 1 | ConvertFrom-Json
                    $finished = $lastEpoch.stopped_early -eq $true -or $lastEpoch.epoch -ge 40
                }
                if ($finished -and (Test-Path -LiteralPath $best -PathType Leaf)) {
                    Write-Host "Skip completed training: $run"
                } else {
                    if (Test-Path -LiteralPath $last) {
                        if (-not $Resume) { throw "$run has last.pt. Add -Resume to continue this suite." }
                        $argsTrain += '--resume'
                    } elseif ((Test-Path -LiteralPath $run) -and @(Get-ChildItem -LiteralPath $run -Force).Count -gt 0) {
                        throw "$run is nonempty but lacks last.pt. Inspect the incomplete run first."
                    }
                    Invoke-Grsf -Arguments $argsTrain
                    if (-not (Test-Path -LiteralPath (Join-Path $run 'best_val_cider.pt') -PathType Leaf)) {
                        throw "Missing selected CE checkpoint: $run"
                    }
                    Set-Content -LiteralPath (Join-Path $run 'completed.txt') -Value 'complete'
                }
            }
            if ($Stage -in @('Evaluate','Both')) {
                $checkpoint = Join-Path $run 'best_val_cider.pt'
                if (-not (Test-Path -LiteralPath $checkpoint)) { throw "Missing checkpoint: $checkpoint" }
                $graph = if ($Split -eq 'test') { $testGraph } else { $valGraph }
                $output = Join-Path $ResultDir "${tag}_${Split}_${EvalTag}"
                if (Test-Path -LiteralPath $output) {
                    $metricFile = Join-Path $output 'metrics.json'
                    $protocolFile = Join-Path $output 'protocol.json'
                    if (-not ((Test-Path $metricFile) -and (Test-Path $protocolFile))) {
                        throw "$output contains incomplete evaluation. Inspect it, or select a new -EvalTag."
                    }
                    $protocol = Get-Content -Raw -LiteralPath $protocolFile | ConvertFrom-Json
                    $hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $checkpoint).Hash.ToLowerInvariant()
                    if ($protocol.checkpoint_sha256 -ne $hash -or $protocol.split -ne $Split -or
                        $protocol.metrics_profile -ne $Metrics -or $protocol.decoding.beams -ne 2 -or
                        [double]$protocol.decoding.alpha -ne 0.8 -or $protocol.decoding.max_tokens -ne 31 -or
                        $protocol.subset -ne $false -or $protocol.variant -ne $variant -or $protocol.seed -ne $seed) {
                        throw "$output belongs to a different checkpoint/protocol. Select a new -EvalTag."
                    }
                    Write-Host "Skip completed matching evaluation: $output" -ForegroundColor Green
                    continue
                }
                $evalArgs = @(
                    'evaluate_grsf.py','--root',$Root,'--checkpoint',$checkpoint,
                    '--split',$Split,'--out-dir',$output,
                    '--num-beams','2','--length-penalty','0.8','--max-tokens','31',
                    '--batch-size','8','--metrics',$Metrics,'--device','cuda'
                )
                if ($graph) { $evalArgs += @('--graph-dir',$graph) }
                Invoke-Grsf -Arguments $evalArgs
            }
        }
    }
    Write-Host "Requested jobs completed: $Stage" -ForegroundColor Green
} finally {
    Pop-Location
}
