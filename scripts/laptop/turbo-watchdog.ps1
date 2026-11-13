<#
.SYNOPSIS
  Keeps the ASUS "Turbo" power scheme active and reports whether the laptop GPU really runs at its full power limit.

.DESCRIPTION
  Why: on this laptop (ASUS ROG Zephyrus S17, RTX 3080 Laptop) locking the screen can drop the machine out of Turbo.
  In the 30 W GPU power-cap state the GPU runs 3-5x slower, and long CUDA runs in that state preceded two bitchecks
  (0x19C). Every GPU measurement and run needs a known-good power state.

  Every -IntervalSeconds the script
    1. re-activates the Turbo power scheme when another one is active (this is the only change it ever makes),
    2. reads the GPU "Current Power Limit" (nvidia-smi -q -d POWER), the AC state and the temperature,
    3. writes a status file (JSON) that the run tooling reads: ok = Turbo active AND on AC AND the GPU limit >= -MinGpuWatts.

  The status file is the guarantee for scripts and agents: a run starts only when `ok` is true and `checked_utc` is fresh
  (older than 3 minutes means the watchdog is not running). It never touches Armoury Crate or any other setting.
  If the Windows scheme is Turbo but the GPU limit is still low, the OEM thermal profile is the cause: the status
  says `ok = false` with the reason `gpu_power_limit_low`; only Armoury Crate (Turbo mode on AC) fixes that.

.PARAMETER IntervalSeconds  Seconds between checks (default 60).
.PARAMETER MinGpuWatts      GPU power limit that counts as "full" (default 100; this GPU's default is 115 W, the capped state was 30 W).
.PARAMETER StatusFile       Where the JSON status is written (default: .git\laptop-turbo-status.json of this checkout, untracked).
.PARAMETER LogFile          Log of state changes and re-activations (default: .git\laptop-turbo-watchdog.log).
.PARAMETER Once             Check once and exit (for a test).
.PARAMETER DryRun           Never change the power scheme; only report (use with -Once to test).

.EXAMPLE
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\laptop\turbo-watchdog.ps1 -Once -DryRun
#>
[CmdletBinding()]
param(
    [int]$IntervalSeconds = 60,
    [int]$MinGpuWatts = 100,
    [string]$StatusFile = '',
    [string]$LogFile = '',
    [switch]$Once,
    [switch]$DryRun
)

$ErrorActionPreference = 'Continue'
$repoGit = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) '.git'
if (-not (Test-Path -LiteralPath $repoGit -PathType Container)) { $repoGit = $env:TEMP }
if (-not $StatusFile) { $StatusFile = Join-Path $repoGit 'laptop-turbo-status.json' }
if (-not $LogFile) { $LogFile = Join-Path $repoGit 'laptop-turbo-watchdog.log' }

function Write-Log([string]$message) {
    $line = '{0:u} {1}' -f (Get-Date).ToUniversalTime(), $message
    Add-Content -LiteralPath $LogFile -Value $line
    Write-Host $line
}

# The scheme named "Turbo" (an ASUS scheme created by Armoury Crate); looked up by name so a re-created GUID still works.
function Get-TurboSchemeGuid {
    $listed = powercfg /list | Out-String
    $match = [regex]::Match($listed, '([0-9a-fA-F-]{36})\s+\(Turbo\)')
    if ($match.Success) { return $match.Groups[1].Value.ToLowerInvariant() }
    return $null
}

function Get-ActiveSchemeGuid {
    $active = powercfg /getactivescheme | Out-String
    $match = [regex]::Match($active, '([0-9a-fA-F-]{36})')
    if ($match.Success) { return $match.Groups[1].Value.ToLowerInvariant() }
    return $null
}

# "Current Power Limit" of the GPU, in watts (the first numeric one under GPU Power Readings); $null when unreadable.
function Get-GpuPowerLimitWatts {
    $lines = nvidia-smi -q -d POWER 2>$null
    foreach ($line in $lines) {
        if ($line -match 'Current Power Limit\s*:\s*([0-9.]+)\s*W') { return [double]$Matches[1] }
    }
    return $null
}

function Get-GpuTemperatureCelsius {
    $value = nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>$null | Select-Object -First 1
    if ($value -match '^\s*\d+') { return [int]$value }
    return $null
}

# True on AC power or when there is no battery at all (BatteryStatus 2 = AC, 6-9 = charging).
function Test-OnAcPower {
    $battery = Get-CimInstance Win32_Battery -ErrorAction SilentlyContinue
    if (-not $battery) { return $true }
    return (@($battery | Where-Object { $_.BatteryStatus -in 2, 6, 7, 8, 9 }).Count -gt 0)
}

function Test-Once {
    $turbo = Get-TurboSchemeGuid
    $active = Get-ActiveSchemeGuid
    $reactivated = $false
    if ($turbo -and $active -ne $turbo) {
        if ($DryRun) {
            Write-Log "dry run: the active scheme is $active, would activate Turbo $turbo"
        } else {
            powercfg /setactive $turbo | Out-Null
            $reactivated = $true
            Write-Log "re-activated the Turbo scheme (was $active)"
            $active = Get-ActiveSchemeGuid
        }
    }
    $gpuWatts = Get-GpuPowerLimitWatts
    $onAc = Test-OnAcPower
    $reasons = @()
    if (-not $turbo) { $reasons += 'turbo_scheme_not_found' }
    elseif ($active -ne $turbo) { $reasons += 'turbo_scheme_not_active' }
    if (-not $onAc) { $reasons += 'on_battery' }
    if ($null -eq $gpuWatts) { $reasons += 'gpu_power_limit_unreadable' }
    elseif ($gpuWatts -lt $MinGpuWatts) { $reasons += 'gpu_power_limit_low' }
    $status = [ordered]@{
        checked_utc       = (Get-Date).ToUniversalTime().ToString('o')
        ok                = ($reasons.Count -eq 0)
        reasons           = $reasons
        turbo_active      = ($turbo -and $active -eq $turbo)
        reactivated       = $reactivated
        on_ac             = $onAc
        gpu_power_limit_w = $gpuWatts
        gpu_temp_c        = (Get-GpuTemperatureCelsius)
        min_gpu_watts     = $MinGpuWatts
        interval_s        = $IntervalSeconds
    }
    $json = $status | ConvertTo-Json
    $temporary = "$StatusFile.tmp"
    Set-Content -LiteralPath $temporary -Value $json -Encoding UTF8
    Move-Item -LiteralPath $temporary -Destination $StatusFile -Force
    return $status
}

$previousOk = $null
do {
    $now = Test-Once
    if ($now.ok -ne $previousOk) {
        $reasonText = if ($now.reasons.Count) { $now.reasons -join ',' } else { 'all good' }
        Write-Log ("state ok={0}: {1} (gpu limit {2} W, {3} C)" -f $now.ok, $reasonText, $now.gpu_power_limit_w, $now.gpu_temp_c)
        $previousOk = $now.ok
    }
    if (-not $Once) { Start-Sleep -Seconds $IntervalSeconds }
} while (-not $Once)
