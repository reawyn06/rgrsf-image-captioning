<#
GRSF v2 one-caption: A00 A01 A10 A11 B0 B1 B2 B3 B4 x seeds 49,206,1404.
Run in the GRSF folder with the OneCaption_Legacy_Aligned patch and early stopping.
EXAMPLES (PowerShell):
  .\GRSF_Train_Evaluate_3Seeds.ps1 -Stage Train
  .\GRSF_Train_Evaluate_3Seeds.ps1 -Stage Train -Resume
  .\GRSF_Train_Evaluate_3Seeds.ps1 -Stage Evaluate -Split val -Metrics core
  .\GRSF_Train_Evaluate_3Seeds.ps1 -Stage Evaluate -Split test -Metrics full
  .\GRSF_Train_Evaluate_3Seeds.ps1 -Stage Both -Split val -Metrics core -Resume
  .\GRSF_Train_Evaluate_3Seeds.ps1 -Stage Train -Variants A00,A01 -Seeds 49 -Resume
  .\GRSF_Train_Evaluate_3Seeds.ps1 -Stage Evaluate -Split test -Metrics core -EvalTag b2_lp08_core_v2

If execution policy blocks this script, run a single process with:
  powershell -ExecutionPolicy Bypass -File .\GRSF_Train_Evaluate_3Seeds.ps1 -Stage Train -Resume

Train: max40 epochs, patience10, min_delta0, constant LR1e-4, one caption/image,
       batch8 accumulation2 workers2. Same settings for every variant/seed.
Evaluate: best_val_cider.pt, full split, beams2, length_penalty0.8, max_tokens31.
core = BLEU1-4 METEOR ROUGE_L CIDEr; full adds SPICE (Java/resources required).
Validation selects models/decoding. Test is final reporting; do not tune on test.
B4 duplicates A10 by architecture; both are included as explicitly requested.
B1 graph-branch-only still uses region visual features; it is not text-only.
27 runs are independent and sequential. No SCST; no frozen/pretrained GNN.
Keep current runs in their original directories. This script uses a NEW suite root.
-Resume requires the same source/config/environment and a compatible last.pt.
It does not migrate old source, old patience5, all-caption or different-batch runs.
Evaluation never silently overwrites results. Completed results are skipped only
if the protocol checkpoint hash and decoding settings match the current request.
Set a new -EvalTag if you intentionally need a separate evaluation.
The output directory is reserved on evaluator failure; inspect it before retrying.
#>
[CmdletBinding()]
param(
    [ValidateSet('Train','Evaluate','Both')][string]$Stage = 'Train',
    [ValidateSet('A00','A01','A10','A11','B0','B1','B2','B3','B4')]
    [string[]]$Variants = @('A00','A01','A10','A11','B0','B1','B2','B3','B4'),
    [int[]]$Seeds = @(49,206,1404),
    [ValidateSet('val','test')][string]$Split = 'val',
    [ValidateSet('cider','core','full')][string]$Metrics = 'core',
    [switch]$Resume,
    [string]$Root = (Split-Path -Parent $PSScriptRoot),
    [string]$SuiteDir = 'runs/suite_onecaption_ep40_pat10',
    [string]$ResultDir = 'results/suite_onecaption_ep40_pat10',
    [string]$EvalTag = '',
    [string]$Python = 'python'
)
$ErrorActionPreference = 'Stop'
$Root = (Resolve-Path -LiteralPath $Root).Path
if (-not (Test-Path (Join-Path $Root 'train_grsf.py'))) {
    throw 'Place this script inside GRSF, or pass -Root with the GRSF folder.'
}
Push-Location $Root
try {
    $trainGraph = Join-Path $Root 'features/graph_v2/6b897b8f6f62ea45/train'
    $valGraph = Join-Path $Root 'features/graph_v2/0aba8d7144d033a8/val'
    $testGraph = Join-Path $Root 'features/graph_v2/855a59ecd61e6914/test'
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
                    '--train-graph',$trainGraph,'--val-graph',$valGraph,
                    '--run-dir',$run,'--caption-policy','one-per-image',
                    '--epochs','40','--patience','10','--min-delta','0',
                    '--batch-size','8','--accumulation','2','--workers','2',
                    '--lr','0.0001','--scheduler','none','--schedule-epochs','40','--device','cuda'
                )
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
                Invoke-Grsf -Arguments @(
                    'evaluate_grsf.py','--root',$Root,'--checkpoint',$checkpoint,
                    '--split',$Split,'--graph-dir',$graph,'--out-dir',$output,
                    '--num-beams','2','--length-penalty','0.8','--max-tokens','31',
                    '--batch-size','8','--metrics',$Metrics,'--device','cuda'
                )
            }
        }
    }
    Write-Host "Requested jobs completed: $Stage" -ForegroundColor Green
} finally {
    Pop-Location
}
