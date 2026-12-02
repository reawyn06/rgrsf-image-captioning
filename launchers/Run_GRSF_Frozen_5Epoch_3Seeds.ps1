[CmdletBinding()]
param(
    [ValidateSet('Train','Evaluate','Both')][string]$Stage = 'Train',
    [ValidateSet('val','test')][string]$Split = 'test',
    [ValidateSet('core','full')][string]$Metrics = 'full',
    [ValidateSet('A10','A11','B1','B2','B3')][string[]]$Variants = @('A10','A11','B1','B2','B3'),
    [ValidateSet(49,206,1404)][int[]]$Seeds = @(49,206,1404),
    [string]$TrainGraph = '',
    [string]$ValGraph = '',
    [string]$TestGraph = '',
    [string]$EvalTag = '',
    [string]$Python = 'python',
    [switch]$Resume
)
$ErrorActionPreference = 'Stop'
$runner = Join-Path (Split-Path -Parent $PSScriptRoot) 'run_frozen_suite.py'
if (-not (Test-Path -LiteralPath $runner -PathType Leaf)) {
    throw "Missing runner: $runner"
}
$selection = @('--seeds') + $Seeds + @('--variants') + $Variants
if ($TrainGraph) { $selection += @('--train-graph',$TrainGraph) }
if ($ValGraph) { $selection += @('--val-graph',$ValGraph) }
if ($TestGraph) { $selection += @('--test-graph',$TestGraph) }
if ($Stage -in @('Train','Both')) {
    $trainArgs = @('--stage','train')
    if ($Resume) { $trainArgs += '--resume' }
    & $Python $runner @trainArgs @selection
    if ($LASTEXITCODE -ne 0) { throw "Training failed with exit code $LASTEXITCODE." }
}
if ($Stage -in @('Evaluate','Both')) {
    $evalArgs = @('--stage','evaluate','--split',$Split,'--metrics',$Metrics)
    if ($EvalTag) { $evalArgs += @('--eval-tag',$EvalTag) }
    & $Python $runner @evalArgs @selection
    if ($LASTEXITCODE -ne 0) { throw "Evaluation failed with exit code $LASTEXITCODE." }
}
