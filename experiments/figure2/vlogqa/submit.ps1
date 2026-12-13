param(
    [string]$KaggleUsername = 'tiennguyenhuu992006',
    [int]$Seed = 2024,
    [ValidateRange(1,1000)][int]$Epochs = 4,
    [double[]]$RelativeFlops = @(0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2),
    [string]$Name = 'vlogqa-phobert-dual-cp',
    [switch]$PrepareOnly,
    [switch]$Smoke
)
$ErrorActionPreference = 'Stop'
$ratioArguments = @($RelativeFlops | ForEach-Object { $_.ToString([System.Globalization.CultureInfo]::InvariantCulture) })
$prepareArguments = @(
    (Join-Path $PSScriptRoot 'prepare.py'), '--username', $KaggleUsername,
    '--seed', $Seed, '--epochs', $Epochs, '--name', $Name, '--relative-flops'
) + $ratioArguments
if ($Smoke) { $prepareArguments += '--smoke' }
python @prepareArguments
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed.' }
$jobDirectory = Join-Path (Join-Path $PSScriptRoot 'jobs') $Name
if ($PrepareOnly) {
    Write-Host "Prepared: $jobDirectory"
    return
}
python (Join-Path $PSScriptRoot 'upload_data.py') --job $jobDirectory
if ($LASTEXITCODE -ne 0) { throw 'Private dataset upload failed; see the error above.' }
kaggle kernels push -p $jobDirectory --accelerator NvidiaTeslaT4
if ($LASTEXITCODE -ne 0) { throw 'Kaggle submission failed.' }
Write-Host "Status: kaggle kernels status $KaggleUsername/$Name"
