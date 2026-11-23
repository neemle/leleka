# test_watchdog.ps1 - dry tests of scripts/laptop/win/watchdog.ps1 (STRA-291). CPU only, no GPU, no real nvidia-smi.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts/laptop/win/test_watchdog.ps1
#
# Exit 0 and the line 'ALL TESTS PASSED (<n> named cases, <m> assertions)' when every case passes, else exit 1.
# A plain assertion script (Pester availability is not assumed). Each `Case` is one named case.
#
# How the dry run works: a fake nvidia-smi (shim.cmd) prints recorded CSV lines from files in a per-test directory: the n-th call
# prints r<n>.csv when that file exists, otherwise default.csv; hang-from.txt makes calls from that number on never return;
# error.flag makes it exit 2. The shim is handed to the watchdog with -NvidiaSmi; the child workload is a ping loop of cmd.exe.
# Time: the clock is injectable. Pure-logic cases run on a VIRTUAL clock (1800 s, 120 s, 600 s and 10 s pass in milliseconds);
# script-level cases use -TimeScale (clock seconds run N times faster than real seconds). Nothing here runs for 30 minutes.
# Outputs go to artifacts\runs\watchdog-tests\<timestamp>\ of the main checkout (git-ignored). Nothing outside it is touched, nothing
# is deleted, no power / system setting is read or changed.
[CmdletBinding()]
param([string]$TestRoot)

$ErrorActionPreference = 'Stop'
$script:Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$script:Watchdog = Join-Path $script:Here 'watchdog.ps1'
. $script:Watchdog -Library

if ([string]::IsNullOrWhiteSpace($TestRoot)) {
    $TestRoot = Join-Path (Join-Path (Join-Path (Resolve-MainCheckout) 'artifacts') 'runs') ('watchdog-tests\' + [DateTime]::Now.ToString('yyyyMMdd-HHmmss'))
}
[void](New-Item -ItemType Directory -Path $TestRoot -Force)
$script:TestRoot = $TestRoot
$script:TreeRoot = Resolve-TreeRoot
$script:Inv = [Globalization.CultureInfo]::InvariantCulture
$script:Results = New-Object System.Collections.ArrayList
$script:Asserts = 0
$script:Spawned = New-Object System.Collections.ArrayList
$script:Seq = 0

# recorded nvidia-smi CSV lines: memory.used, clocks.sm, clocks.mem, power.draw, pstate, throttle reasons, enforced.power.limit, temp, util
$L = @{
    Idle    = '1200, 210, 405, 12.00, P8, 0x0000000000000001, 139.00, 45, 0'
    Load    = '9000, 1710, 6001, 95.00, P0, 0x0000000000000000, 139.00, 72, 93'
    Oem4    = '9000, 450, 810, 30.00, P5, 0x0000000000000004, 139.00, 70, 93'
    Oem20   = '9000, 450, 810, 30.00, P5, 0x0000000000000020, 139.00, 70, 93'
    Hot     = '9000, 1710, 6001, 95.00, P0, 0x0000000000000000, 139.00, 91, 93'
    LowLim  = '9000, 1710, 6001, 95.00, P0, 0x0000000000000000, 51.00, 72, 93'
    NaLim   = '9000, 1710, 6001, 95.00, P0, 0x0000000000000000, [N/A], 72, 93'
    EmptyLim = '9000, 1710, 6001, 95.00, P0, 0x0000000000000000, , 72, 93'
    Absent  = '9000, 1710, 6001, 95.00, P0, 0x0000000000000000, 72, 93'
    P5Idle  = '1200, 210, 405, 12.00, P5, 0x0000000000000001, 139.00, 45, 0'
    Cap4Idle = '1200, 210, 405, 12.00, P8, 0x0000000000000005, 139.00, 45, 0'
    Cap20Idle = '1200, 210, 405, 12.00, P8, 0x0000000000000021, 139.00, 45, 0'
    Below99 = '1200, 210, 405, 12.00, P8, 0x0000000000000001, 99.00, 45, 0'
    At100   = '1200, 210, 405, 12.00, P8, 0x0000000000000001, 100.00, 45, 0'
}
$CHILD_LONG = '/c ping -n 120 127.0.0.1 >nul'
$CHILD_SHORT = '/c ping -n 4 127.0.0.1 >nul'

function Check {
    param([bool]$Cond, [string]$Msg)
    $script:Asserts++
    if (-not $Cond) { throw ('assertion failed: ' + $Msg) }
}

function Case {
    param([string]$Name, [scriptblock]$Body)
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $before = $script:Asserts
    try {
        & $Body
        [void]$script:Results.Add(@{ Name = $Name; Ok = $true; Msg = '' })
        Write-Host ('PASS ' + $Name + ' (' + ($script:Asserts - $before) + ' assertions, ' + [math]::Round($sw.Elapsed.TotalSeconds, 1) + ' s)')
    } catch {
        [void]$script:Results.Add(@{ Name = $Name; Ok = $false; Msg = $_.Exception.Message })
        Write-Host ('FAIL ' + $Name + ': ' + $_.Exception.Message)
    }
}

function Q { param([string]$S) return '"' + $S + '"' }

function New-TestDir {
    param([string]$Name)
    $script:Seq++
    $d = Join-Path $script:TestRoot ($script:Seq.ToString('00') + '-' + $Name)
    [void](New-Item -ItemType Directory -Path $d -Force)
    [void](New-Item -ItemType Directory -Path (Join-Path $d 'shim') -Force)
    return $d
}

# Writes the shim and the recorded lines. r1 is the preflight call; default.csv serves every later call.
function New-Shim {
    param([string]$Dir, [string]$First = $L.Idle, [string]$Default = $L.Load)
    $sd = Join-Path $Dir 'shim'
    $cmd = @(
        '@echo off',
        'setlocal EnableDelayedExpansion',
        'set n=0',
        'if exist "%SHIM_DIR%\calls.txt" set /p n=<"%SHIM_DIR%\calls.txt"',
        'set /a n+=1',
        '>"%SHIM_DIR%\calls.txt" echo !n!',
        'if exist "%SHIM_DIR%\hang-from.txt" (',
        '  set /p h=<"%SHIM_DIR%\hang-from.txt"',
        '  if !n! GEQ !h! ping -n 300 127.0.0.1 >nul',
        ')',
        'if exist "%SHIM_DIR%\error.flag" (',
        '  echo query failed 1>&2',
        '  exit /b 2',
        ')',
        'if exist "%SHIM_DIR%\r!n!.csv" (',
        '  type "%SHIM_DIR%\r!n!.csv"',
        '  exit /b 0',
        ')',
        'type "%SHIM_DIR%\default.csv"',
        'exit /b 0') -join "`r`n"
    [IO.File]::WriteAllText((Join-Path $sd 'shim.cmd'), $cmd + "`r`n", [Text.Encoding]::ASCII)
    [IO.File]::WriteAllText((Join-Path $sd 'r1.csv'), $First + "`r`n", [Text.Encoding]::ASCII)
    [IO.File]::WriteAllText((Join-Path $sd 'default.csv'), $Default + "`r`n", [Text.Encoding]::ASCII)
    $env:SHIM_DIR = $sd
    return (Join-Path $sd 'shim.cmd')
}

function Set-ShimFile {
    param([string]$Dir, [string]$Name, [string]$Text)
    [IO.File]::WriteAllText((Join-Path (Join-Path $Dir 'shim') $Name), $Text + "`r`n", [Text.Encoding]::ASCII)
}

function Start-WD {
    param([string]$Dir, [string]$RunId, [string]$Extra)
    $art = Join-Path $Dir 'artifacts'
    $args1 = '-NoProfile -ExecutionPolicy Bypass -File ' + (Q $script:Watchdog) + ' -RunId ' + $RunId + ' -NvidiaSmi ' + (Q (Join-Path $Dir 'shim\shim.cmd')) + ' -ArtifactsRoot ' + (Q $art) + ' ' + $Extra
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = 'powershell.exe'
    $psi.Arguments = $args1
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    $psi.EnvironmentVariables['SHIM_DIR'] = (Join-Path $Dir 'shim')
    $p = [System.Diagnostics.Process]::Start($psi)
    [void]$script:Spawned.Add($p)
    return @{ Proc = $p; Out = $p.StandardOutput.ReadToEndAsync(); Err = $p.StandardError.ReadToEndAsync(); Art = $art; RunId = $RunId; Sw = [Diagnostics.Stopwatch]::StartNew() }
}

function Wait-WD {
    param($H, [int]$TimeoutMs = 120000)
    if (-not $H.Proc.WaitForExit($TimeoutMs)) {
        [void](Stop-PidTree -RootPid $H.Proc.Id)
        throw ('watchdog run ' + $H.RunId + ' did not finish in ' + $TimeoutMs + ' ms')
    }
    $H.Proc.WaitForExit()
    $summary = $null
    $sp = Join-Path (Join-Path (Join-Path $H.Art 'runs') $H.RunId) 'watchdog_summary.json'
    if (Test-Path -LiteralPath $sp) { $summary = [IO.File]::ReadAllText($sp) | ConvertFrom-Json }
    return @{ Exit = $H.Proc.ExitCode; Out = $H.Out.Result; Err = $H.Err.Result; Summary = $summary; Art = $H.Art; RunId = $H.RunId; Secs = $H.Sw.Elapsed.TotalSeconds
              RunRoot = (Join-Path (Join-Path $H.Art 'runs') $H.RunId) }
}

function Invoke-WD {
    param([string]$Dir, [string]$RunId, [string]$Extra, [int]$TimeoutMs = 120000)
    return Wait-WD (Start-WD -Dir $Dir -RunId $RunId -Extra $Extra) $TimeoutMs
}

function Test-Alive { param([int]$ProcId) return ($null -ne (Get-Process -Id $ProcId -ErrorAction SilentlyContinue)) }

function Test-AllDead {
    param($Pids)
    foreach ($id in @($Pids)) { if (Test-Alive ([int]$id)) { return $false } }
    return $true
}

function New-S37File {
    param([string]$Path, [scriptblock]$Mutate)
    $boot = [IO.File]::ReadAllText((Join-Path $script:TreeRoot 'scripts\laptop\win\thresholds\2026-10-28-s3-1-laptop-thresholds.bootstrap.json')) | ConvertFrom-Json
    $boot.thresholds_source = 'S3.7'
    $boot.run.PSObject.Properties.Remove('cap_minutes')
    if ($null -ne $Mutate) { & $Mutate $boot }
    [IO.File]::WriteAllText($Path, ($boot | ConvertTo-Json -Depth 10), (New-Object Text.UTF8Encoding $false))
}

function New-GoodSample {
    param([string]$Line, [double]$T)
    $s = ConvertTo-GpuSample $Line
    $s.T = $T
    return $s
}

$bootstrapPath = Join-Path $script:TreeRoot 'scripts\laptop\win\thresholds\2026-10-28-s3-1-laptop-thresholds.bootstrap.json'
$thBoot = Read-Thresholds -Path $bootstrapPath
$tStart = [Diagnostics.Stopwatch]::StartNew()
Write-Host ('test root: ' + $TestRoot)

# ===================================================================== preflight (AC1)
Case 'preflight_refuse_below_threshold' {
    $d = New-TestDir 'pre-below'
    [void](New-Shim $d -First $L.Below99)
    $r = Invoke-WD $d 'pre-below' '-PreflightOnly'
    Check ($r.Exit -eq 4) ('exit 4 expected, got ' + $r.Exit + ' / ' + $r.Out)
    Check ($r.Out -match 'REFUSED.*below the 100 W threshold') ('reason names the threshold: ' + $r.Out)
    Check ($null -ne $r.Summary -and $r.Summary.outcome -eq 'REFUSED' -and $null -eq $r.Summary.child_pid) 'summary says REFUSED and no child was started'
}

Case 'preflight_limit_boundary_100' {
    $d = New-TestDir 'pre-100'
    $shim = New-Shim $d -First $L.At100
    $clk = New-Clock
    $pf = Invoke-Preflight -Th $thBoot -Exe $shim -Clock $clk
    Check $pf.Ok ('exactly 100 W is accepted like lap_run.sh (l+0 >= 100): ' + ($pf.Reasons -join ';'))
    Set-ShimFile $d 'calls.txt' '0'
    Set-ShimFile $d 'r1.csv' $L.Below99
    $pf2 = Invoke-Preflight -Th $thBoot -Exe $shim -Clock $clk
    Check (-not $pf2.Ok) '99 W is refused'
}

Case 'preflight_refuse_sw_power_cap' {
    $d = New-TestDir 'pre-cap'
    [void](New-Shim $d -First $L.Cap4Idle)
    $r = Invoke-WD $d 'pre-cap' '-PreflightOnly'
    Check ($r.Exit -eq 4) ('exit 4 expected, got ' + $r.Exit)
    Check ($r.Out -match 'SW power cap active at idle') ('reason: ' + $r.Out)
}

Case 'preflight_refuse_sw_thermal_slowdown' {
    $d = New-TestDir 'pre-thermal'
    [void](New-Shim $d -First $L.Cap20Idle)
    $r = Invoke-WD $d 'pre-thermal' '-PreflightOnly'
    Check ($r.Exit -eq 4) ('exit 4 expected, got ' + $r.Exit)
    Check ($r.Out -match 'SW thermal slowdown active at idle') ('reason: ' + $r.Out)
}

Case 'preflight_refuse_p5' {
    $d = New-TestDir 'pre-p5'
    [void](New-Shim $d -First $L.P5Idle)
    $r = Invoke-WD $d 'pre-p5' '-PreflightOnly'
    Check ($r.Exit -eq 4) ('exit 4 expected, got ' + $r.Exit)
    Check ($r.Out -match 'performance state P5') ('reason: ' + $r.Out)
}

# ===================================================================== kills under load (AC1), script level, real child
function Test-KillRun {
    param([string]$Name, [string]$Violation, [string]$ExpectReason)
    $d = New-TestDir $Name
    [void](New-Shim $d -First $L.Idle -Default $Violation)
    Set-ShimFile $d 'r2.csv' $L.Load
    Set-ShimFile $d 'r3.csv' $L.Load
    $r = Invoke-WD $d $Name ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_LONG) + ' -TimeoutSeconds 60')
    Check ($r.Exit -eq 5) ('exit 5 (killed by a sample rule) expected, got ' + $r.Exit + ' / ' + $r.Out + $r.Err)
    Check ($r.Summary.outcome -eq 'ABORTED') ('outcome ' + $r.Summary.outcome)
    Check ($r.Summary.reason -match $ExpectReason) ('reason "' + $r.Summary.reason + '" should match ' + $ExpectReason)
    Check (@($r.Summary.killed_pids).Count -ge 2) 'the child (cmd.exe) and its ping were killed'
    Check (Test-AllDead $r.Summary.killed_pids) 'every killed pid is gone'
    Check (-not (Test-Alive ([int]$r.Summary.child_pid))) 'the child is gone'
    Check (Test-Path -LiteralPath (Join-Path $r.RunRoot 'abort.txt')) 'abort.txt written'
    $stamp = [IO.File]::ReadAllText((Join-Path $r.Art 'locks\last_gpu_run.json')) | ConvertFrom-Json
    Check ($stamp.aborted -eq $true) 'the cool-down stamp records an abort (600 s)'
    Check (-not (Test-Path -LiteralPath (Join-Path $r.Art 'locks\LAPTOP_GPU.lock'))) 'the lock the watchdog created is released after an abort'
}

Case 'kill_p5_throttle_0x4' { Test-KillRun 'kill-0x4' $L.Oem4 'P5, memory 810 MHz.*0x4.*OEM profile' }
Case 'kill_p5_throttle_0x20' { Test-KillRun 'kill-0x20' $L.Oem20 'P5, memory 810 MHz.*0x20.*OEM profile' }
Case 'kill_over_temperature' { Test-KillRun 'kill-hot' $L.Hot 'temperature 91 C above 90 C' }
Case 'kill_limit_below_threshold' { Test-KillRun 'kill-lowlim' $L.LowLim 'power limit 51 W below the 100 W floor' }

# ===================================================================== pure rules on the virtual clock
Case 'p5_idle_reason_not_oem' {
    # monitor.sh: a plain P5 with reason 0x1 while the model loads, a P5 at 2000 MHz, or a low memory clock outside P5 are not aborted
    $v1 = Get-Violations (ConvertTo-GpuSample '9000, 450, 810, 30.00, P5, 0x0000000000000001, 139.00, 70, 93') $thBoot
    $v2 = Get-Violations (ConvertTo-GpuSample '9000, 450, 2000, 30.00, P5, 0x0000000000000004, 139.00, 70, 93') $thBoot
    $v3 = Get-Violations (ConvertTo-GpuSample '9000, 450, 810, 30.00, P0, 0x0000000000000004, 139.00, 70, 93') $thBoot
    $v4 = Get-Violations (ConvertTo-GpuSample '9000, 450, 1999, 30.00, P5, 0x0000000000000024, 139.00, 70, 93') $thBoot
    Check ($v1.Count -eq 0) 'P5 + reason 0x1 is not the OEM profile'
    Check ($v2.Count -eq 0) 'memory clock 2000 MHz is not below 2000'
    Check ($v3.Count -eq 0) 'P0 is not the OEM profile'
    Check ($v4.Contains('oem')) 'P5, 1999 MHz, 0x24 is'
    $v5 = Get-Violations (ConvertTo-GpuSample '9000, 450, 6001, 30.00, P0, 0x0, 100.00, 90, 93') $thBoot
    Check ($v5.Count -eq 0) 'exactly 100 W and exactly 90 C are not violations (monitor.sh: < 100, -gt 90)'
}

Case 'confirm_samples_two' {
    $th2 = $thBoot.Clone()
    $th2.ConfirmSamples = 2
    $st = New-WatchState -Th $th2 -StartAt 0.0 -TimeoutS 1800
    $bad = New-GoodSample $L.Hot 1.0
    $ok = New-GoodSample $L.Load 2.0
    Check ($null -eq (Step-Watch -State $st -Now 1.0 -Samples @($bad) -ChildAlive $true)) 'one hot sample does not abort with confirm_samples 2'
    Check ($null -eq (Step-Watch -State $st -Now 2.0 -Samples @($ok) -ChildAlive $true)) 'a good sample resets the count'
    Check ($null -eq (Step-Watch -State $st -Now 3.0 -Samples @((New-GoodSample $L.Hot 3.0)) -ChildAlive $true)) 'hot again: first'
    $v = Step-Watch -State $st -Now 4.0 -Samples @((New-GoodSample $L.Hot 4.0)) -ChildAlive $true
    Check ($null -ne $v -and $v.Kind -eq 'ABORT') 'two consecutive hot samples abort'
    $st1 = New-WatchState -Th $thBoot -StartAt 0.0 -TimeoutS 1800
    $v1 = Step-Watch -State $st1 -Now 1.0 -Samples @($bad) -ChildAlive $true
    Check ($null -ne $v1 -and $v1.Kind -eq 'ABORT') 'default confirm_samples 1 is the immediate monitor.sh trigger'
}

Case 'stall_gap_10s' {
    $st = New-WatchState -Th $thBoot -StartAt 0.0 -TimeoutS 1800
    Check ($null -eq (Step-Watch -State $st -Now 10.0 -Samples @() -ChildAlive $true)) 'a gap of exactly 10 s is not a stall (monitor.sh: -gt 10)'
    $v = Step-Watch -State $st -Now 10.01 -Samples @() -ChildAlive $true
    Check ($null -ne $v -and $v.Kind -eq 'STALL') 'a gap above 10 s is a STALL'
    $st2 = New-WatchState -Th $thBoot -StartAt 0.0 -TimeoutS 1800
    $v2 = Step-Watch -State $st2 -Now 10.6 -Samples @((New-GoodSample $L.Load 10.5)) -ChildAlive $true
    Check ($null -ne $v2 -and $v2.Kind -eq 'STALL') 'a late sample that proves the gap (10.5 s after the previous) is a STALL too'
    # whole supervisor loop on the virtual clock: samples at 1..5 s, then silence
    $clk = New-Clock -Virtual
    $script:nextAt = 1.0
    $script:killed = 0
    $child = @{ IsAlive = { $true }; Kill = { $script:killed++; return @(4242) } }
    $source = @{ Drain = { $out = @(); while ($clk.T -ge $script:nextAt -and $script:nextAt -le 5.0) { $out += New-GoodSample $L.Load $script:nextAt; $script:nextAt += 1.0 }; $out } }
    $v3 = Invoke-Supervise -Clock $clk -Th $thBoot -Child $child -Source $source -TimeoutS 1800 -Tick 0.25
    Check ($v3.Kind -eq 'STALL') ('virtual loop ends in STALL, got ' + $v3.Kind)
    Check ($v3.At -gt 15.0 -and $v3.At -le 15.5) ('detected just after last good + 10 s: ' + $v3.At)
    Check ($script:killed -eq 1) 'the child is killed once'
    # missing samples (timeouts) every second never refresh the clock: STALL after 10 s as well
    $clk2 = New-Clock -Virtual
    $script:nextAt = 1.0
    $source2 = @{ Drain = { $out = @(); while ($clk2.T -ge $script:nextAt) { $out += @{ Ok = $false; Why = 'timeout after 5 s'; T = $script:nextAt }; $script:nextAt += 1.0 }; $out } }
    $v4 = Invoke-Supervise -Clock $clk2 -Th $thBoot -Child $child -Source $source2 -TimeoutS 1800 -Tick 0.25
    Check ($v4.Kind -eq 'STALL' -and $v4.Missing -ge 10) ('missing samples alone end in STALL: ' + $v4.Kind + ' missing ' + $v4.Missing)
}

Case 'timeout_1800s_injected_clock' {
    $clk = New-Clock -Virtual
    $script:nextAt = 1.0
    $script:killed = 0
    $child = @{ IsAlive = { $true }; Kill = { $script:killed++; return @(4242) } }
    $source = @{ Drain = { $out = @(); while ($clk.T -ge $script:nextAt) { $out += New-GoodSample $L.Load $script:nextAt; $script:nextAt += 1.0 }; $out } }
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $v = Invoke-Supervise -Clock $clk -Th $thBoot -Child $child -Source $source -TimeoutS 1800 -Tick 1.0
    Check ($v.Kind -eq 'TIMEOUT') ('timeout verdict, got ' + $v.Kind + ' ' + $v.Reason)
    Check ($v.At -ge 1800.0 -and $v.At -lt 1801.5) ('fired at the 1,800th clock second, not before: ' + $v.At)
    Check ($script:killed -eq 1) 'the child is killed once'
    Check ($sw.Elapsed.TotalSeconds -lt 60) ('1,800 clock seconds took ' + [math]::Round($sw.Elapsed.TotalSeconds, 1) + ' real seconds')
    $st = New-WatchState -Th $thBoot -StartAt 0.0 -TimeoutS 1800
    $g = New-GoodSample $L.Load 1799.0
    $st.LastGoodAt = 1799.0
    Check ($null -eq (Step-Watch -State $st -Now 1799.99 -Samples @($g) -ChildAlive $true)) '1799.99 s: still running'
    $st.LastGoodAt = 1800.0
    $v2 = Step-Watch -State $st -Now 1800.0 -Samples @() -ChildAlive $true
    Check ($null -ne $v2 -and $v2.Kind -eq 'TIMEOUT') '1800.0 s: timeout'
}

Case 'timeout_script_level_time_scale' {
    $d = New-TestDir 'timeout-scaled'
    [void](New-Shim $d -First $L.Idle -Default $L.Load)
    $r = Invoke-WD $d 'timeout-scaled' ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_LONG) + ' -TimeoutSeconds 12 -TimeScale 4')
    Check ($r.Exit -eq 6) ('exit 6 (timeout) expected, got ' + $r.Exit + ' / ' + $r.Out + $r.Err)
    Check ($r.Summary.outcome -eq 'TIMEOUT') 'outcome TIMEOUT'
    Check ($r.Summary.detected_at_s -ge 12 -and $r.Summary.detected_at_s -lt 14) ('detected at ' + $r.Summary.detected_at_s + ' clock seconds')
    Check (Test-AllDead $r.Summary.killed_pids) 'the child tree is gone'
}

Case 'bootstrap_cap_refuses_long_timeout' {
    $d = New-TestDir 'cap'
    [void](New-Shim $d)
    $r = Invoke-WD $d 'cap' ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_SHORT) + ' -TimeoutSeconds 1800')
    Check ($r.Exit -eq 2) ('exit 2 expected, got ' + $r.Exit)
    Check ($r.Out -match 'cap a run at 15 minutes') ('message: ' + $r.Out)
}

# ===================================================================== cool-down (AC1), injected clock
Case 'cooldown_120s_injected_clock' {
    $stamp = [pscustomobject]@{ end_epoch = 1000.0; aborted = $false }
    Check ((Get-CooldownRemaining -Stamp $stamp -WallNow 1000.0 -Th $thBoot) -eq 120.0) 'right after a run: 120 s'
    Check ((Get-CooldownRemaining -Stamp $stamp -WallNow 1100.0 -Th $thBoot) -eq 20.0) '100 s later: 20 s'
    Check ((Get-CooldownRemaining -Stamp $stamp -WallNow 1120.0 -Th $thBoot) -eq 0.0) '120 s later: none'
    Check ((Get-CooldownRemaining -Stamp $null -WallNow 1000.0 -Th $thBoot) -eq 0.0) 'no previous run: none'
    $clk = New-Clock -Virtual
    $rem = Get-CooldownRemaining -Stamp $stamp -WallNow (1000.0 + $clk.T) -Th $thBoot
    Invoke-ClockSleep $clk $rem
    Check ($clk.T -eq 120.0) 'the wait advances the injected clock by 120 s without sleeping'
    # script level: a normal-end stamp aged 90 s: 30 clock seconds remain = 1.5 real seconds at -TimeScale 20 (an abort stamp of the
    # same age would leave 510 s, so 30 s proves the 120 s rule is the one applied)
    $d = New-TestDir 'cooldown-120'
    [void](New-Shim $d)
    [void](New-Item -ItemType Directory -Path (Join-Path $d 'artifacts\locks') -Force)
    $now = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0 - 90.0
    [IO.File]::WriteAllText((Join-Path $d 'artifacts\locks\last_gpu_run.json'), ('{"end_epoch": ' + $now.ToString('0.###', $script:Inv) + ', "aborted": false, "run_id": "prev"}'))
    $r = Invoke-WD $d 'cooldown-120' '-PreflightOnly -TimeScale 20'
    Check ($r.Exit -eq 0) ('preflight ok after the wait, exit ' + $r.Exit + ' / ' + $r.Out)
    Check ($r.Out -match 'cool-down (2[6-9]|30) s') ('cool-down line: ' + $r.Out)
    Check ($r.Secs -lt 20) ('30 clock seconds took ' + [math]::Round($r.Secs, 1) + ' real seconds')
}

Case 'cooldown_600s_injected_clock' {
    $stamp = [pscustomobject]@{ end_epoch = 1000.0; aborted = $true }
    Check ((Get-CooldownRemaining -Stamp $stamp -WallNow 1000.0 -Th $thBoot) -eq 600.0) 'right after an abort: 600 s'
    Check ((Get-CooldownRemaining -Stamp $stamp -WallNow 1599.0 -Th $thBoot) -eq 1.0) '599 s later: 1 s'
    Check ((Get-CooldownRemaining -Stamp $stamp -WallNow 1600.0 -Th $thBoot) -eq 0.0) '600 s later: none'
    $d = New-TestDir 'cooldown-600'
    [void](New-Shim $d)
    [void](New-Item -ItemType Directory -Path (Join-Path $d 'artifacts\locks') -Force)
    # an abort stamp aged 570 s: 30 clock seconds remain (a normal-end stamp of that age would leave none)
    $now = [DateTimeOffset]::UtcNow.ToUnixTimeMilliseconds() / 1000.0 - 570.0
    [IO.File]::WriteAllText((Join-Path $d 'artifacts\locks\last_gpu_run.json'), ('{"end_epoch": ' + $now.ToString('0.###', $script:Inv) + ', "aborted": true, "run_id": "prev"}'))
    $r = Invoke-WD $d 'cooldown-600' '-PreflightOnly -TimeScale 20'
    Check ($r.Exit -eq 0) ('preflight ok after the wait, exit ' + $r.Exit + ' / ' + $r.Out)
    Check ($r.Out -match 'cool-down (2[6-9]|30) s') ('cool-down line: ' + $r.Out)
    $d2 = New-TestDir 'cooldown-600-garbled'
    [void](New-Shim $d2)
    [void](New-Item -ItemType Directory -Path (Join-Path $d2 'artifacts\locks') -Force)
    [IO.File]::WriteAllText((Join-Path $d2 'artifacts\locks\last_gpu_run.json'), 'not json')
    $r2 = Invoke-WD $d2 'cooldown-600-garbled' '-PreflightOnly -TimeScale 600'
    Check ($r2.Out -match 'cool-down (5[5-9][0-9]|600) s') ('an unreadable stamp is treated as an abort that just ended (fail closed): ' + $r2.Out)
}

# ===================================================================== fail closed (AC2)
Case 'fail_closed_na' {
    foreach ($variant in @(@('na', $L.NaLim), @('empty', $L.EmptyLim))) {
        $d = New-TestDir ('fc-' + $variant[0])
        [void](New-Shim $d -First $variant[1])
        $r = Invoke-WD $d ('fc-pre-' + $variant[0]) '-PreflightOnly'
        Check ($r.Exit -eq 4) ('preflight with enforced.power.limit ' + $variant[0] + ' refuses with exit 4, got ' + $r.Exit)
        Check ($r.Out -match 'unreadable: enforced.power.limit') ('reason: ' + $r.Out)
        # a run in progress: idle is fine, then the limit turns unreadable
        $d2 = New-TestDir ('fc-run-' + $variant[0])
        [void](New-Shim $d2 -First $L.Idle -Default $variant[1])
        $r2 = Invoke-WD $d2 ('fc-run-' + $variant[0]) ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_LONG) + ' -TimeoutSeconds 60')
        Check ($r2.Exit -eq 5) ('a run with an unreadable limit is killed (exit 5), got ' + $r2.Exit + ' / ' + $r2.Out)
        Check ($r2.Summary.reason -match 'unreadable: enforced.power.limit') ('abort reason: ' + $r2.Summary.reason)
        Check (Test-AllDead $r2.Summary.killed_pids) 'the child is gone'
    }
}

Case 'fail_closed_absent' {
    # power.limit populated (the old field) but enforced.power.limit absent: the line has one field too few
    $d = New-TestDir 'fa-pre'
    [void](New-Shim $d -First $L.Absent)
    $r = Invoke-WD $d 'fa-pre' '-PreflightOnly'
    Check ($r.Exit -eq 4) ('preflight refuses with exit 4, got ' + $r.Exit)
    Check ($r.Out -match 'malformed nvidia-smi line') ('reason: ' + $r.Out)
    $d2 = New-TestDir 'fa-run'
    [void](New-Shim $d2 -First $L.Idle -Default $L.Absent)
    $r2 = Invoke-WD $d2 'fa-run' ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_LONG) + ' -TimeoutSeconds 60')
    Check ($r2.Exit -eq 5) ('a run with the limit absent is killed (exit 5), got ' + $r2.Exit + ' / ' + $r2.Out)
    Check ($r2.Summary.reason -match 'malformed nvidia-smi line') ('abort reason: ' + $r2.Summary.reason)
    Check (Test-AllDead $r2.Summary.killed_pids) 'the child is gone'
}

# ===================================================================== 5 s call timeout, stall off the sampler thread (AC3)
Case 'call_timeout_missing_sample' {
    $d = New-TestDir 'call-timeout'
    [void](New-Shim $d -First $L.Idle -Default $L.Load)
    Set-ShimFile $d 'hang-from.txt' '2'
    # -TimeScale 5: the 5 s call timeout is 1 real second, the 10 s gap 2 real seconds
    $r = Invoke-WD $d 'call-timeout' ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_LONG) + ' -TimeoutSeconds 60 -TimeScale 5')
    Check ($r.Exit -eq 7) ('exit 7 (STALL) expected, got ' + $r.Exit + ' / ' + $r.Out + $r.Err)
    Check ($r.Summary.outcome -eq 'STALL') 'outcome STALL'
    Check (Test-Path -LiteralPath (Join-Path $r.RunRoot 'STALL')) 'the STALL file is written'
    $rows = @(Get-Content -LiteralPath (Join-Path $r.RunRoot 'samples.tsv') | Where-Object { $_ -match '^run\t' })
    $missing = @($rows | Where-Object { ($_ -split "`t")[3] -eq '0' -and ($_ -split "`t")[4] -match '^timeout after 5 s' })
    Check ($missing.Count -ge 1) ('a hung call is recorded as a missing sample after 5 s (' + $missing.Count + ' rows)')
    $firstMissing = [double](($missing[0] -split "`t")[1])
    $sinceStart = $firstMissing - $r.Summary.last_good_at_s   # last_good_at_s is the supervision start when no good sample ever came
    Check ($sinceStart -ge 4.9 -and $sinceStart -lt 10.0) ('the first missing sample arrives 5 clock seconds after its call started (the sampler runspace start-up adds a little): ' + $sinceStart)
    $gap = $r.Summary.detected_at_s - $r.Summary.last_good_at_s
    Check ($gap -gt 10.0 -and $gap -lt 12.0) ('the stall is declared at 10 s without a good sample, not when the sampler returns (it is still blocked in its next call): ' + $gap)
    Check ($r.Summary.samples_missing -ge 1) 'samples_missing recorded'
    Check (Test-AllDead $r.Summary.killed_pids) 'the child is gone'
    Check (Test-Path -LiteralPath (Join-Path $r.Art 'locks\LAPTOP_GPU.lock')) 'after a STALL the lock the watchdog created is kept (all GPU work stops)'
}

Case 'nvidia_smi_error_is_missing_sample' {
    $d = New-TestDir 'smi-error'
    $shim = New-Shim $d
    Set-ShimFile $d 'error.flag' 'x'
    $clk = New-Clock
    $q = Invoke-NvidiaQuery -Exe $shim -TimeoutS 5 -Clock $clk
    Check (-not $q.Ok -and $q.Why -match 'exit code 2') ('a failing query is a missing sample: ' + $q.Why)
    $pf = Invoke-Preflight -Th $thBoot -Exe $shim -Clock $clk
    Check (-not $pf.Ok -and ($pf.Reasons -join ';') -match 'no reading') 'and the preflight fails closed on it'
}

# ===================================================================== own PID tree only; lock (AC4)
Case 'same_image_name_survives' {
    $other = Start-Process -FilePath 'ping.exe' -ArgumentList '-n 120 127.0.0.1' -WindowStyle Hidden -PassThru
    [void]$script:Spawned.Add($other)
    try {
        $d = New-TestDir 'same-image'
        [void](New-Shim $d -First $L.Idle -Default $L.Oem4)
        Set-ShimFile $d 'r2.csv' $L.Load
        $r = Invoke-WD $d 'same-image' ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_LONG) + ' -TimeoutSeconds 60')
        Check ($r.Exit -eq 5) ('the child was killed, exit ' + $r.Exit)
        Check ($r.Summary.killed_pids.Count -ge 2) 'the child ping.exe and its cmd.exe were killed'
        Check (-not (@($r.Summary.killed_pids) -contains $other.Id)) 'the unrelated ping.exe is not in the killed list'
        Check (-not $other.HasExited) 'an unrelated ping.exe (same image name as the child of the child) is still alive'
    } finally {
        if (-not $other.HasExited) { Stop-Process -Id $other.Id -Force }
    }
}

Case 'lock_exclusive_user_dir' {
    # in-process: the lock file is created exclusively in the lock directory with leaf, run id, PID, UTC and boot time
    $d = New-TestDir 'lock-excl'
    $ld = Join-Path $d 'artifacts\locks'
    $a = Enter-Lock -LockDir $ld -RunId 'run-a' -Leaf 'STRA-291'
    Check ($a.Mode -eq 'created') 'standalone with no lock: created'
    Check ((Split-Path -Leaf $a.Path) -eq 'LAPTOP_GPU.lock' -and (Split-Path -Parent $a.Path) -eq $ld) 'in artifacts\locks'
    $second = $null
    try { $second = [IO.File]::Open($a.Path, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None) } catch [IO.IOException] { $second = $null }
    Check ($null -eq $second) 'a second exclusive creation fails'
    $b = Enter-Lock -LockDir $ld -RunId 'run-b' -Leaf 'STRA-291'
    Check ($b.Mode -eq 'refused') ('a second job is refused while the file is held: ' + $b.Reason)
    $a.Stream.Dispose()
    $j = [IO.File]::ReadAllText($a.Path) | ConvertFrom-Json
    Check ($j.leaf -eq 'STRA-291' -and $j.run_id -eq 'run-a' -and $j.pid -eq $PID -and $j.utc -and $j.boot_time -eq (Get-BootTimeUtc)) 'contents: leaf, run id, PID, UTC, boot time'
    $c = Enter-Lock -LockDir $ld -RunId 'run-c' -Leaf 'x'
    Check ($c.Mode -eq 'refused' -and $c.Reason -match 'never stolen') 'a lock left behind (even by a dead process) is never stolen'
    # script level: a watchdog holds the lock for the whole run; the file cannot be opened or created by anyone else
    $d2 = New-TestDir 'lock-excl-live'
    [void](New-Shim $d2 -First $L.Idle -Default $L.Load)
    $h = Start-WD -Dir $d2 -RunId 'lock-live' -Extra ('-Leaf STRA-291 -ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_LONG) + ' -TimeoutSeconds 60')
    $lp = Join-Path $d2 'artifacts\locks\LAPTOP_GPU.lock'
    $deadline = [DateTime]::UtcNow.AddSeconds(30)
    while (-not (Test-Path -LiteralPath $lp) -and [DateTime]::UtcNow -lt $deadline) { Start-Sleep -Milliseconds 100 }
    Check (Test-Path -LiteralPath $lp) 'the standalone watchdog created the lock file'
    $third = $null
    try { $third = [IO.File]::Open($lp, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None) } catch [IO.IOException] { $third = $null }
    Check ($null -eq $third) 'while it runs a second exclusive creation fails'
    # lock refusal on a second job (AC1), while the first is running
    $rb = Invoke-WD $d2 'lock-second' '-PreflightOnly'
    Check ($rb.Exit -eq 3) ('the second job is refused with exit 3, got ' + $rb.Exit + ' / ' + $rb.Out)
    Check ($rb.Out -match 'LOCK REFUSED') ('message: ' + $rb.Out)
    Check (Test-Path -LiteralPath $lp) 'the first lock is untouched'
    Set-ShimFile $d2 'default.csv' $L.Oem4   # end the first run quickly
    $ra = Wait-WD $h
    Check ($ra.Exit -eq 5) ('the first run ended by the injected violation, exit ' + $ra.Exit)
    Check (-not (Test-Path -LiteralPath $lp)) 'and released its lock'
}

Case 'lock_refusal_second_job' {
    $d = New-TestDir 'lock-second'
    $ld = Join-Path $d 'artifacts\locks'
    [void](New-Item -ItemType Directory -Path $ld -Force)
    $holder = $L.Idle   # any text: the first job is simulated by a held lock of another run
    $a = Enter-Lock -LockDir $ld -RunId 'first-job' -Leaf 'STRA-254'
    [void](New-Shim $d)
    $r = Invoke-WD $d 'second-job' ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_SHORT) + ' -TimeoutSeconds 60')
    $a.Stream.Dispose()
    Check ($r.Exit -eq 3) ('exit 3 expected, got ' + $r.Exit + ' / ' + $r.Out)
    Check ($null -eq $r.Summary) 'no run root, no child, no nvidia-smi call for a refused job'
    Check (-not (Test-Path -LiteralPath (Join-Path $d 'shim\calls.txt'))) 'the GPU was not even queried'
}

Case 'lock_existing_matching' {
    $d = New-TestDir 'lock-match'
    $ld = Join-Path $d 'artifacts\locks'
    [void](New-Item -ItemType Directory -Path $ld -Force)
    $lp = Join-Path $ld 'LAPTOP_GPU.lock'
    $runner = [ordered]@{ leaf = 'STRA-316'; run_id = 'R-match'; pid = 4321; utc = [DateTime]::UtcNow.ToString('o'); boot_time = (Get-BootTimeUtc) }
    [IO.File]::WriteAllText($lp, ($runner | ConvertTo-Json), (New-Object Text.UTF8Encoding $false))
    $before = (Get-FileHash -LiteralPath $lp -Algorithm SHA256).Hash
    [void](New-Shim $d -First $L.Idle -Default $L.Load)
    $r = Invoke-WD $d 'R-match' ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_SHORT) + ' -TimeoutSeconds 60')
    Check ($r.Exit -eq 0) ('the run proceeds, exit ' + $r.Exit + ' / ' + $r.Out)
    Check ($r.Summary.lock_mode -eq 'verified') ('lock verified, not created: ' + $r.Summary.lock_mode)
    Check ((Get-FileHash -LiteralPath $lp -Algorithm SHA256).Hash -eq $before) 'the runner lock file is unchanged and still there'
    $locks = @(Get-ChildItem -LiteralPath $ld -Filter '*.lock' -File)
    Check ($locks.Count -eq 1) 'no second lock file was created'
}

Case 'lock_existing_other_run_refused' {
    $d = New-TestDir 'lock-other'
    $ld = Join-Path $d 'artifacts\locks'
    [void](New-Item -ItemType Directory -Path $ld -Force)
    $lp = Join-Path $ld 'LAPTOP_GPU.lock'
    $runner = [ordered]@{ leaf = 'STRA-316'; run_id = 'R-other'; pid = 4321; utc = [DateTime]::UtcNow.ToString('o'); boot_time = (Get-BootTimeUtc) }
    [IO.File]::WriteAllText($lp, ($runner | ConvertTo-Json), (New-Object Text.UTF8Encoding $false))
    $before = (Get-FileHash -LiteralPath $lp -Algorithm SHA256).Hash
    [void](New-Shim $d)
    $r = Invoke-WD $d 'R-mine' ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_SHORT) + ' -TimeoutSeconds 60')
    Check ($r.Exit -eq 3) ('exit 3 expected, got ' + $r.Exit + ' / ' + $r.Out)
    Check ($r.Out -match 'held by run R-other') ('message names the holder: ' + $r.Out)
    Check ((Get-FileHash -LiteralPath $lp -Algorithm SHA256).Hash -eq $before) 'the file is untouched'
    # a lock from another boot is not trusted even when the run id matches
    $old = [ordered]@{ leaf = 'STRA-316'; run_id = 'R-mine'; pid = 4321; utc = '2026-01-01T00:00:00Z'; boot_time = '2026-01-01T00:00:00.0000000Z' }
    [IO.File]::WriteAllText($lp, ($old | ConvertTo-Json), (New-Object Text.UTF8Encoding $false))
    $r2 = Invoke-WD $d 'R-mine' ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_SHORT) + ' -TimeoutSeconds 60')
    Check ($r2.Exit -eq 3 -and $r2.Out -match 'another boot') ('a lock from another boot is refused: ' + $r2.Out)
}

# ===================================================================== evidence for the S0.1 record (AC6)
Case 'sample_series_sha256' {
    $d = New-TestDir 'series'
    [void](New-Shim $d -First $L.Idle -Default $L.Load)
    $r = Invoke-WD $d 'series' ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_SHORT) + ' -TimeoutSeconds 60')
    Check ($r.Exit -eq 0) ('completed run, exit ' + $r.Exit + ' / ' + $r.Out + $r.Err)
    $sf = Join-Path $r.RunRoot 'samples.tsv'
    Check (Test-Path -LiteralPath $sf) 'the sample series file exists in the run root'
    $h = (Get-FileHash -LiteralPath $sf -Algorithm SHA256).Hash.ToLowerInvariant()
    Check ($r.Summary.sample_series_sha256 -eq $h) 'summary carries the sha256 of the series file'
    Check ($r.Out -match ('SAMPLE_SERIES_SHA256=' + $h)) 'and so does the output line'
    $text = [IO.File]::ReadAllText($sf)
    Check (-not $text.Contains("`r")) 'LF line endings (stable hash across tools)'
    Check ($text -match '(?m)^# thresholds_source=BOOTSTRAP$' -and $text -match '(?m)^# thresholds_sha256=[0-9a-f]{64}$') 'the series records thresholds_source and the thresholds sha256'
    $rows = @($text -split "`n" | Where-Object { $_ -match '^(pre|run)\t' })
    Check ($rows.Count -ge 3) ('1 Hz rows recorded (' + $rows.Count + ')')
    Check ($rows[0] -match '^pre\t' -and $rows[1] -match '^run\t') 'preflight row first, then the run rows'
    Check ($r.Summary.outcome -eq 'COMPLETED' -and $r.Summary.child_exit_code -eq 0) 'child exit code recorded'
    Check (-not (Test-Path -LiteralPath (Join-Path $r.Art 'locks\LAPTOP_GPU.lock'))) 'lock released'
    $stamp = [IO.File]::ReadAllText((Join-Path $r.Art 'locks\last_gpu_run.json')) | ConvertFrom-Json
    Check ($stamp.aborted -eq $false) 'a normal end stamps the 120 s cool-down, not the 600 s one'
}

Case 'thresholds_source_bootstrap' {
    $d = New-TestDir 'th-boot'
    [void](New-Shim $d -First $L.Idle -Default $L.Load)
    $r = Invoke-WD $d 'th-boot' ('-ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_SHORT) + ' -TimeoutSeconds 60')
    Check ($r.Exit -eq 0) ('starts with only the BOOTSTRAP file present, exit ' + $r.Exit + ' / ' + $r.Out)
    Check ($r.Summary.thresholds_source -eq 'BOOTSTRAP') 'summary: thresholds_source BOOTSTRAP'
    Check ($r.Summary.thresholds_sha256 -eq (Get-FileHash -LiteralPath $bootstrapPath -Algorithm SHA256).Hash.ToLowerInvariant()) 'summary: sha256 of the bootstrap file'
    Check ((Get-Content -LiteralPath (Join-Path $r.RunRoot 'samples.tsv') -TotalCount 5) -contains '# thresholds_source=BOOTSTRAP') 'series header: thresholds_source=BOOTSTRAP'
    Check ($r.Summary.power_limit_source -eq 'enforced.power.limit') 'power_limit_source enforced.power.limit'
    $d2 = New-TestDir 'th-boot-floor'
    [void](New-Shim $d2 -First $L.Below99)
    $r2 = Invoke-WD $d2 'th-boot-floor' '-PreflightOnly'
    Check ($r2.Exit -eq 4) 'the BOOTSTRAP floor (100 W) is applied'
}

Case 'thresholds_source_s37' {
    $d = New-TestDir 'th-s37'
    $td = Join-Path $d 'thresholds'
    [void](New-Item -ItemType Directory -Path $td -Force)
    Copy-Item -LiteralPath $bootstrapPath -Destination (Join-Path $td '2026-10-28-s3-1-laptop-thresholds.bootstrap.json')
    $s37 = Join-Path $td '2026-10-29-s3-7-laptop-thresholds.json'
    New-S37File $s37 { param($t) $t.under_load.temperature_ceiling_c = 85; $t.idle_preflight.limit_min_w = 130; $t.under_load.power_limit_floor_w = 125 }
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($null -ne $py) {
        $chk = & py -3 (Join-Path $script:TreeRoot 'scripts\laptop\win\thresholds\2026-10-28-s3-1-check_bootstrap.py') --validate $s37
        Check ($LASTEXITCODE -eq 0) ('the S3.7 fixture validates against the STRA-256 schema: ' + ($chk -join ' '))
    }
    # 87 C passes the bootstrap ceiling (90) and breaks the S3.7 one (85): proof that the S3.7 file is the one applied
    [void](New-Shim $d -First $L.Idle -Default '9000, 1710, 6001, 95.00, P0, 0x0000000000000000, 139.00, 87, 93')
    $r = Invoke-WD $d 'th-s37' ('-ThresholdsDir ' + (Q $td) + ' -ChildCommand cmd.exe -ChildArguments ' + (Q $CHILD_LONG) + ' -TimeoutSeconds 1800')
    Check ($r.Exit -eq 5) ('killed by the S3.7 ceiling, exit ' + $r.Exit + ' / ' + $r.Out + $r.Err)
    Check ($r.Summary.thresholds_source -eq 'S3.7') ('summary: thresholds_source S3.7, got ' + $r.Summary.thresholds_source)
    Check ($r.Summary.thresholds_sha256 -eq (Get-FileHash -LiteralPath $s37 -Algorithm SHA256).Hash.ToLowerInvariant()) 'summary: sha256 of the S3.7 file'
    Check ($r.Summary.reason -match 'temperature 87 C above 85 C') ('stricter S3.7 ceiling applied: ' + $r.Summary.reason)
    Check ((Get-Content -LiteralPath (Join-Path $r.RunRoot 'samples.tsv') -TotalCount 5) -contains '# thresholds_source=S3.7') 'series header: thresholds_source=S3.7'
    Check ($r.Out -notmatch 'cap a run at') 'no 15 minute cap with the S3.7 file: a 1,800 s timeout is accepted'
    $d2 = New-TestDir 'th-s37-idle'
    [void](New-Shim $d2 -First $L.At100)
    $r2 = Invoke-WD $d2 'th-s37-idle' ('-ThresholdsFile ' + (Q $s37) + ' -PreflightOnly')
    Check ($r2.Exit -eq 4 -and $r2.Out -match 'below the 130 W threshold') ('the S3.7 preflight limit (130 W) is applied: ' + $r2.Out)
}

Case 'thresholds_looser_refused' {
    $d = New-TestDir 'th-loose'
    $td = Join-Path $d 'thresholds'
    [void](New-Item -ItemType Directory -Path $td -Force)
    New-S37File (Join-Path $td '2026-10-29-s3-7-laptop-thresholds.json') { param($t) $t.under_load.temperature_ceiling_c = 95 }
    [void](New-Shim $d)
    $r = Invoke-WD $d 'th-loose' ('-ThresholdsDir ' + (Q $td) + ' -PreflightOnly')
    Check ($r.Exit -eq 2) ('a file looser than monitor.sh is refused with exit 2, got ' + $r.Exit)
    Check ($r.Out -match 'temperature_ceiling_c') ('message: ' + $r.Out)
    Check (-not (Test-Path -LiteralPath (Join-Path $d 'shim\calls.txt'))) 'nvidia-smi was not called'
}

Case 'child_exit_code_nonzero' {
    $d = New-TestDir 'child-rc'
    [void](New-Shim $d)
    $r = Invoke-WD $d 'child-rc' ('-ChildCommand cmd.exe -ChildArguments ' + (Q '/c exit 3') + ' -TimeoutSeconds 60')
    Check ($r.Exit -eq 1) ('watchdog exit 1 when the child fails, got ' + $r.Exit + ' / ' + $r.Out)
    Check ($r.Summary.child_exit_code -eq 3 -and $r.Summary.outcome -eq 'CHILD_FAILED') 'child exit code 3 recorded'
}

# ===================================================================== read-only guarantee (AC5)
Case 'no_forbidden_calls_ac5' {
    Push-Location $script:TreeRoot
    try {
        $out = & powershell -NoProfile -Command "Select-String -Path scripts/laptop/win/watchdog.ps1 -Pattern 'powercfg|Set-ExecutionPolicy|Set-ItemProperty|taskkill /im|Stop-Process -Name|(^|[^a-z])bash ' | Where-Object Line -NotMatch '^\s*#'"
        Check ($null -eq $out -or @($out).Count -eq 0) ('no forbidden call on a non-comment line: ' + ($out -join ' | '))
        $extra = @(Select-String -Path 'scripts/laptop/win/watchdog.ps1' -Pattern 'nvidia-smi\s+-(pl|lgc|rgc|lmc|rmc|pm|r)\b|--power-limit|--lock-gpu|--persistence|New-ItemProperty|Remove-ItemProperty|reg\s+add|reg\.exe|Set-Service|Stop-Service|Restart-Computer|Stop-Computer|shutdown|Start-Process.*-Verb' | Where-Object { $_.Line -notmatch '^\s*#' })
        Check ($extra.Count -eq 0) ('no setting-changing call: ' + (($extra | ForEach-Object { $_.Line.Trim() }) -join ' | '))
        $kills = @(Select-String -Path 'scripts/laptop/win/watchdog.ps1' -Pattern 'Stop-Process' | Where-Object { $_.Line -notmatch '^\s*#' })
        Check (($kills.Count -ge 1) -and (@($kills | Where-Object { $_.Line -notmatch 'Stop-Process -Id ' }).Count -eq 0)) 'the only kill is Stop-Process -Id <spawned pid tree>'
    } finally { Pop-Location }
}

# ===================================================================== summary
# leftovers: only processes this script itself started and still holds a handle to (a finished one has HasExited true)
foreach ($sp in @($script:Spawned)) {
    try { if (-not $sp.HasExited) { [void](Stop-PidTree -RootPid $sp.Id) } } catch { }
}
$failed = @($script:Results | Where-Object { -not $_.Ok })
Write-Host ''
Write-Host ('cases: ' + $script:Results.Count + ', assertions: ' + $script:Asserts + ', failed: ' + $failed.Count + ', time: ' + [math]::Round($tStart.Elapsed.TotalSeconds, 1) + ' s')
if ($failed.Count -gt 0) {
    foreach ($f in $failed) { Write-Host ('  FAILED ' + $f.Name + ': ' + $f.Msg) }
    exit 1
}
Write-Host ('ALL TESTS PASSED (' + $script:Results.Count + ' named cases, ' + $script:Asserts + ' assertions)')
exit 0
