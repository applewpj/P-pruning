param(
    [Parameter(Mandatory=$true)][string]$KaggleUsername,
    [ValidateSet('both','kcm','mask_tuning')][string]$Method='both',
    [double[]]$RelativeFlops=@(.9,.8,.7,.6,.5,.4,.3,.2),
    [switch]$PrepareOnly
)
$ErrorActionPreference='Stop'
$ratios=@($RelativeFlops | ForEach-Object {$_.ToString([Globalization.CultureInfo]::InvariantCulture)})
python (Join-Path $PSScriptRoot 'prepare.py') --username $KaggleUsername --method $Method --ratios @ratios
if ($LASTEXITCODE -ne 0) { throw 'Packaging failed' }
if ($PrepareOnly) { return }
$upload = Join-Path $PSScriptRoot 'upload'
$reference = "$KaggleUsername/vlogqa-postprune-input"
kaggle datasets status $reference
if ($LASTEXITCODE -eq 0) {
    kaggle datasets version -p $upload -m "Method $Method ratios $($ratios -join ',')"
} else {
    kaggle datasets create -p $upload
}
if ($LASTEXITCODE -ne 0) { throw 'Dataset upload failed' }
$ready = $false
for ($attempt = 0; $attempt -lt 60; $attempt++) {
    $status = kaggle datasets status $reference 2>&1 | Out-String
    Write-Host $status.Trim()
    if ($LASTEXITCODE -eq 0 -and $status -match '(?i)ready') {
        $ready = $true
        break
    }
    if ($status -match '(?i)error|failed') { throw "Dataset processing failed: $status" }
    Start-Sleep -Seconds 10
}
if (-not $ready) { throw 'Dataset is not ready yet. Recheck its status before submitting.' }
kaggle kernels push -p (Join-Path $PSScriptRoot 'job')
if ($LASTEXITCODE -ne 0) { throw 'Kaggle push failed' }
Write-Host "Status: kaggle kernels status $KaggleUsername/vlogqa-phobert-postprune"
