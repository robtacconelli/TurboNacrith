# Start the desktop app on a Windows runner, watch it, and close it the way a user would.
#
#   gui-start.ps1 -Exe <turbonacrith-gui.exe> -Name <case> -Out <folder>
#                 [-AppArgs '--demo'] [-Env 'K=V;K2=V2'] [-Seconds 40] [-Expect alive|any]
#                 [-Config <folder>]
#
# Writes into <Out>\<Name>\: the app's log files, screenshots of the desktop (after 6 s and at the
# end), and one result line, also appended to <Out>\results.txt:
#   <name>: alive after 40 s, first frame drawn, closed with exit code 0
#   <name>: ended after 7 s with exit code 0xC0000005
# -Expect alive (the gate): exit 1 unless the app drew a frame, stayed up for -Seconds and
# ended with exit code 0 after the close request. -Expect any: always exit 0 (a probe).
param(
    [Parameter(Mandatory = $true)][string]$Exe,
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$AppArgs = '',
    [string]$Env = '',
    [int]$Seconds = 40,
    [ValidateSet('alive', 'any')][string]$Expect = 'any',
    [string]$Config = ''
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
        Write-Host "screenshot: $file ($($b.Width)x$($b.Height))"
    } catch {
        Write-Host "screenshot failed: $($_.Exception.Message)"
    }
}

# the app's environment: its own settings folder, no message boxes (they would wait for a click)
$set = @{ 'TURBONACRITH_CONFIG_DIR' = $Config; 'TURBONACRITH_GUI_NO_DIALOGS' = '1' }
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
foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }

$t0 = Get-Date
$shot1 = $false
while (-not $p.HasExited -and ((Get-Date) - $t0).TotalSeconds -lt $Seconds) {
    Start-Sleep -Milliseconds 500
    if (-not $shot1 -and ((Get-Date) - $t0).TotalSeconds -ge 6) { $shot1 = $true; Shot (Join-Path $dir 'screen-6s.png') }
}
$secs = [int]((Get-Date) - $t0).TotalSeconds
$log = Join-Path $Config 'turbonacrith-gui.log'
if ($p.HasExited) {
    $code = '0x{0:X8}' -f $p.ExitCode
    $result = "${Name}: ended after $secs s with exit code $code"
    $ok = $false
} else {
    $p.Refresh()
    Write-Host "window: handle $($p.MainWindowHandle) title '$($p.MainWindowTitle)'"
    Shot (Join-Path $dir 'screen-end.png')
    $closed = $p.CloseMainWindow()
    if (-not $p.WaitForExit(30000)) {
        $p.Kill(); $p.WaitForExit(5000) | Out-Null
        $result = "${Name}: alive after $Seconds s; did NOT end within 30 s of the close request (killed)"
        $ok = $false
    } else {
        $code = '0x{0:X8}' -f $p.ExitCode
        $result = "${Name}: alive after $Seconds s; close request sent ($closed); ended with exit code $code"
        $ok = ($p.ExitCode -eq 0)
    }
}
$drawn = $false
if (Test-Path $log) {
    $text = Get-Content -Raw $log
    $drawn = $text -match 'first frame presented'
    if ($text -match 'drawing with (.*)') { $result += "; renderer: $($Matches[1].Trim())" }
}
if ($drawn) { $result += '; first frame presented' } else { $result += '; NO frame presented according to the log'; $ok = $false }
Write-Host $result
Add-Content -Path (Join-Path $Out 'results.txt') -Value $result
foreach ($f in @('turbonacrith-gui.previous.log', 'turbonacrith-gui.log')) {
    $lf = Join-Path $Config $f
    if (Test-Path $lf) {
        Copy-Item $lf (Join-Path $dir $f)
        Write-Host "----- $f"
        Get-Content $lf | Select-Object -First 400 | ForEach-Object { Write-Host $_ }
    }
}
Write-Host "-----"
if ($Expect -eq 'alive' -and -not $ok) { exit 1 }
exit 0
