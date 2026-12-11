# Start the desktop app on a Windows runner, watch it, and close it the way a user would.
#
#   gui-start.ps1 -Exe <turbonacrith-gui.exe> -Name <case> -Out <folder>
#                 [-AppArgs '--demo'] [-Env 'K=V;K2=V2'] [-Seconds 40]
#                 [-Expect alive|crash|restart|any] [-EndSecs 5]
#                 [-Config <folder>] [-MustLog 'regex', ...] [-MustLogFirst 'regex', ...]
#
# Writes into <Out>\<Name>\: the app's log files and screenshots of the desktop (after 6 s and
# at the end), and appends one result line to <Out>\results.txt.
# -Expect alive (a gate): the app drew a frame (the log's "drawn-frame check ... drawn"), stayed
#   up for -Seconds, and ended with exit code 0 after the close request (WM_CLOSE).
# -Expect crash: the app ended with 0xC0000005 and its log has the crash note.
# -Expect restart: the gpu window is made to fail (-Env 'TURBONACRITH_GUI_TEST_GPU_FAIL=...',
#   see crates/tn-gui/src/rescue.rs). The first process must start the app again in software
#   mode and be gone within -EndSecs of the failure it logged, with exit code 0; then exactly
#   one app process with one window is left (the new one): it must draw, tell the user why,
#   stay up for -Seconds and end with exit code 0 after the close request. -MustLogFirst: every
#   pattern must be found in the first process's log (what failed, and when).
# -MustLog: every pattern must be found in the log. -Expect any: report only.
# The exit code is 1 when an expectation fails.
param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$AppArgs = '',
    [string]$Env = '',
    [int]$Seconds = 40,
    [ValidateSet('alive', 'crash', 'restart', 'any')][string]$Expect = 'alive',
    [double]$EndSecs = 5,
    [string]$Config = '',
    [string[]]$MustLog = @(),
    [string[]]$MustLogFirst = @()
)
$ErrorActionPreference = 'Continue'
$dir = Join-Path $Out $Name
New-Item -ItemType Directory -Force -Path $dir | Out-Null
if ($Config -eq '') { $Config = Join-Path $dir 'config' }
New-Item -ItemType Directory -Force -Path $Config | Out-Null

function Shot([string]$file) {
    try {
        Add-Type -AssemblyName System.Windows.Forms, System.Drawing
        $b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
        $bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
        $g = [System.Drawing.Graphics]::FromImage($bmp)
        $g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
        $bmp.Save($file, [System.Drawing.Imaging.ImageFormat]::Png)
        $g.Dispose(); $bmp.Dispose()
    } catch {
        Write-Host "screenshot failed: $($_.Exception.Message)"
    }
}

# the app's environment: its own settings folder, no message boxes (they would wait for a
# click), and the read-back of a drawn frame
$set = @{ 'TURBONACRITH_CONFIG_DIR' = $Config; 'TURBONACRITH_GUI_NO_DIALOGS' = '1'; 'TURBONACRITH_GUI_CHECK' = '1' }
foreach ($kv in ($Env -split ';')) {
    if ($kv -match '^([^=]+)=(.*)$') { $set[$Matches[1]] = $Matches[2] }
}
$saved = @{}
foreach ($k in $set.Keys) { $saved[$k] = [Environment]::GetEnvironmentVariable($k); [Environment]::SetEnvironmentVariable($k, $set[$k]) }

Write-Host "=== $Name : $Exe $AppArgs   (env: $Env)"
$sp = @{ FilePath = $Exe; PassThru = $true; WorkingDirectory = $dir }
if ($AppArgs -ne '') { $sp['ArgumentList'] = $AppArgs }
$p = Start-Process @sp
$null = $p.Handle   # keeps the exit code readable after the process ends
foreach ($k in $saved.Keys) {
    if ($null -eq $saved[$k]) { Remove-Item -ErrorAction SilentlyContinue "Env:$k" } else { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
}

$t0 = Get-Date
$restartOk = $true
$restartText = ''
if ($Expect -eq 'restart') {
    # 1. the first process ends soon after its failure
    while (-not $p.HasExited -and ((Get-Date) - $t0).TotalSeconds -lt 60) { Start-Sleep -Milliseconds 100 }
    $gone = ((Get-Date) - $t0).TotalSeconds
    if ($p.HasExited) { $code1 = '0x{0:X8}' -f $p.ExitCode } else { $p.Kill(); $p.WaitForExit(5000) | Out-Null; $code1 = 'killed' }
    # the new process moves the first log aside when it starts
    $prevLog = Join-Path $Config 'turbonacrith-gui.previous.log'
    $prevText = ''
    for ($i = 0; $i -lt 50; $i++) {
        if (Test-Path $prevLog) { $prevText = Get-Content -Raw $prevLog; if ($prevText -match 'started again in software mode') { break } }
        Start-Sleep -Milliseconds 100
    }
    $inv = [Globalization.CultureInfo]::InvariantCulture
    $failAt = $null; $child = $null
    if ($prevText -match '\[\s*([0-9.]+)s\] the window failed') { $failAt = [double]::Parse($Matches[1], $inv) }
    if ($prevText -match 'started again in software mode \(process (\d+)\)') { $child = [int]$Matches[1] }
    $restartText = "first process exit code $code1, gone $($gone.ToString('0.00', $inv)) s after its start"
    if ($code1 -ne '0x00000000') { $restartOk = $false }
    if ($null -eq $failAt -or $null -eq $child) {
        $restartOk = $false; $restartText += '; MISSING in the first log: the failure or the restart'
    } else {
        $lag = $gone - $failAt
        $restartText += ", failure logged at $($failAt.ToString('0.000', $inv)) s: gone $($lag.ToString('0.00', $inv)) s after it (limit $EndSecs s); new process $child"
        if ($lag -gt $EndSecs) { $restartOk = $false; $restartText += ' (TOO LATE)' }
    }
    foreach ($m in $MustLogFirst) {
        if ($prevText -notmatch $m) { $restartOk = $false; $restartText += "; MISSING in the first log: '$m'" }
    }
    # 2. one process with one window is left: the new one
    $procs = @()
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Milliseconds 500
        $procs = @(Get-Process -Name 'turbonacrith-gui' -ErrorAction SilentlyContinue)
        if (@($procs | Where-Object { $_.MainWindowHandle -ne [IntPtr]::Zero }).Count -ge 1) { break }
    }
    $windows = @($procs | Where-Object { $_.MainWindowHandle -ne [IntPtr]::Zero })
    $restartText += "; app processes now: $($procs.Count) ($(($procs | ForEach-Object { $_.Id }) -join ' ')), with a window: $($windows.Count)"
    if ($procs.Count -ne 1 -or $windows.Count -ne 1 -or $null -eq $child -or $procs[0].Id -ne $child) { $restartOk = $false; $restartText += ' (WRONG)' }
    # from here on the new process is the one watched and closed
    if ($null -ne $child) {
        $c = Get-Process -Id $child -ErrorAction SilentlyContinue
        if ($null -ne $c) { $p = $c; $null = $p.Handle }
    }
    $restartText += '; '
}
$shot1 = $false
while (-not $p.HasExited -and ((Get-Date) - $t0).TotalSeconds -lt $Seconds) {
    Start-Sleep -Milliseconds 500
    if (-not $shot1 -and ((Get-Date) - $t0).TotalSeconds -ge 6) { $shot1 = $true; Shot (Join-Path $dir 'screen-6s.png') }
}
$secs = [int]((Get-Date) - $t0).TotalSeconds
$alive = $false
$code = $null
if ($p.HasExited) {
    $code = '0x{0:X8}' -f $p.ExitCode
    $result = "${Name}: ${restartText}ended after $secs s with exit code $code"
} else {
    $alive = $true
    $p.Refresh()
    Shot (Join-Path $dir 'screen-end.png')
    $closed = $p.CloseMainWindow()
    if (-not $p.WaitForExit(30000)) {
        $p.Kill(); $p.WaitForExit(5000) | Out-Null
        $result = "${Name}: ${restartText}alive after $Seconds s; did NOT end within 30 s of the close request (killed)"
    } else {
        $code = '0x{0:X8}' -f $p.ExitCode
        $result = "${Name}: ${restartText}alive after $Seconds s, window '$($p.MainWindowTitle)'; close request sent ($closed); ended with exit code $code"
    }
}
$log = Join-Path $Config 'turbonacrith-gui.log'
$text = ''
if (Test-Path $log) { $text = Get-Content -Raw $log }
if ($text -match 'drawing mode: (\S+)') { $result += "; mode $($Matches[1])" }
if ($text -match 'first frame: ([^;]*)') { $result += "; $($Matches[1].Trim())" }
$drawn = $text -match 'drawn-frame check: .*: drawn'
if ($text -match '(drawn-frame check: [^\r\n]*)') { $result += "; $($Matches[1])" } else { $result += '; no drawn-frame check in the log' }

$ok = $true
switch ($Expect) {
    'alive' { $ok = $alive -and ($code -eq '0x00000000') -and $drawn }
    'crash' { $ok = ($code -eq '0xC0000005') -and ($text -match 'CRASH: exception 0xC0000005') }
    'restart' {
        $ok = $restartOk -and $alive -and ($code -eq '0x00000000') -and $drawn
        foreach ($m in @('drawing mode: software \(forced', 'told the user: The graphics card')) {
            if ($text -notmatch $m) { $ok = $false; $result += "; MISSING in the log: '$m'" }
        }
    }
    'any' { $ok = $true }
}
foreach ($m in $MustLog) {
    if ($text -notmatch $m) { $ok = $false; $result += "; MISSING in the log: '$m'" }
}
$result = $(if ($ok) { 'PASS ' } else { 'FAIL ' }) + $result
Write-Host $result
Add-Content -Path (Join-Path $Out 'results.txt') -Value $result
foreach ($f in @('turbonacrith-gui.previous.log', 'turbonacrith-gui.log')) {
    $lf = Join-Path $Config $f
    if (Test-Path $lf) {
        Copy-Item $lf (Join-Path $dir $f)
        Write-Host "----- $f"
        Get-Content $lf | Select-Object -First 300 | ForEach-Object { Write-Host $_ }
    }
}
Write-Host "-----"
if (-not $ok -and $Expect -ne 'any') { exit 1 }
exit 0
