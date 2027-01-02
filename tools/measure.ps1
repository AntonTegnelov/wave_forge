<#
.SYNOPSIS
Builds Wave Forge, runs its measurements, and zips the results.

.DESCRIPTION
What it measures and why is in docs/guides/measuring.md, which is also the step-by-step
guide. In short, on each graphics API in -Apis:
  - Bevy (#39): frame times while a city streams, on Bevy's device and on one of the solver's own,
    at a walk and in flight, and with smaller batches (wave_forge_bevy/examples/frame_times.rs);
    and (#318) the same target drawn by wgpu alone (wave_forge_bevy/examples/wgpu_frame_times.rs).
  - Godot (#39, P1): frame times while the city streams with its models drawn, on Forward+, with
    what drawing a chunk costs Godot's thread (wave_forge_godot/godot/measure_city.gd).
  - Godot (#166, P2): grass, ground levels of detail and far ground on Forward+ (render_ground.gd,
    render_lods.gd, render_far.gd), what grass costs at eye level at a radius of 2 with every
    blade and at radii of 3 and 4 thinning with distance (measure_grass.gd), and the hills preset
    seen oblique and from the top, where its far ground fills the picture (measure_far.gd).
And once, P3: the history example's first towns, on a first run and a second one, and the
small city preset's time to a playable area and to its first town with no kernels cached and with
them (measure_first_play.gd); the golden
stages test, which checks the stages come out on Windows bit for bit as recorded on Linux; and
(#71, P1) what a cave volume costs a chunk, three times, while a player walks through it
(measure_volume.gd, headless).
And M1: the maximal preset's continent baked once ahead of time, headless (measure_world_run.gd), then
played from what it baked on each graphics API, walking and flying, on Forward+ (measure_playback.gd).
And P1 on a stage world: a camera walked into the small city preset on each graphics API, on Forward+
(measure_city_preset.gd); and P2: a camera flown over the hills preset generated live with its far
ground out to 2 km (measure_view.gd); and P6: the islands preset's preview showing a changed
parameter, its near stages alone and with its far ground (measure_preview.gd). And M2, once, headless: a new world made from nothing, the
game's history and then the whole continent (examples/new_world/measure.gd). And (#277) the
addon's demo scene exported with Godot's shader baker on and off, each export's first seconds run
cold three times (first_frames.gd); this downloads Godot's export templates (1.2 GB) once.
And, only when asked for with -Only p5 and -IntegratedGpu, P5: the small city preset reduced (a
view of 3 chunks, navigation 2 and grass 1 out, no far ground) walked on the integrated GPU, on
each graphics API, on Forward+ (measure_city_preset.gd --reduced).

Everything goes into measurements/<date-time>/ in the repository, and a zip of it next to that
folder. A run that fails is recorded and the others go on; the script ends with a non-zero exit code
if any failed.

Works in Windows PowerShell 5.1 and PowerShell 7, on Windows and on Linux (where only Vulkan runs,
and the windowed runs need a display).

On Linux with an NVIDIA GPU, where the development machine shares its GPU and CPU with other
projects, it samples both before and after each run, while nothing of its own is running, and writes
what the others used to load.txt. A run waits up to -WaitMinutes for the GPU to be idle, then runs
anyway and is marked busy.

.PARAMETER Godot
The Godot 4.8 executable. On Windows use the *_console.exe, which prints to the terminal. Without
it, the script downloads Godot 4.8 into the build directory once.

.PARAMETER BuildDir
Where Godot is downloaded to, worlds are baked and, unless CARGO_TARGET_DIR is set, Cargo builds.
Several GB; keep it off a nearly full drive. Defaults to %LOCALAPPDATA%\wave_forge on Windows and
~/.cache/wave_forge elsewhere.

.PARAMETER Apis
The graphics APIs to measure on: vulkan, d3d12 or both (the default on Windows).

.PARAMETER Seconds
How long each measured phase lasts. Default 20.

.PARAMETER Only
Run only some parts: baker, bevy, godot, ground, history, m1, m2, p5, preset, stages, volume.
Default all but p5, which needs -IntegratedGpu.

.PARAMETER IntegratedGpu
For p5: the index Godot gives the integrated GPU among the machine's GPUs, which Godot prints at
start with --verbose. Godot runs on it with --gpu-index.

.PARAMETER WaitMinutes
How long a run waits for other programs to leave the GPU, on Linux. Default 10.

.PARAMETER SkipBuild
Use what an earlier run built.

.EXAMPLE
powershell -ExecutionPolicy Bypass -File tools\measure.ps1
#>
[CmdletBinding()]
param(
    [string]$Godot = "",
    [string]$BuildDir = "",
    [string[]]$Apis = @(),
    [int]$Seconds = 20,
    [string[]]$Only = @("baker", "bevy", "godot", "ground", "history", "m1", "m2", "preset", "stages", "volume"),
    [int]$IntegratedGpu = -1,
    [int]$WaitMinutes = 10,
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$GodotVersion = "4.8"
$OnWindows = ($PSVersionTable.PSEdition -eq "Desktop") -or $IsWindows
$Repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if ($BuildDir -eq "") {
    if ($OnWindows) { $BuildDir = Join-Path $env:LOCALAPPDATA "wave_forge" }
    else { $BuildDir = Join-Path $HOME ".cache/wave_forge" }
}
# `-File` hands a list as one string, `a,b`, so both forms are split here.
$Apis = @($Apis | ForEach-Object { $_ -split "," } | Where-Object { $_ -ne "" })
$Only = @($Only | ForEach-Object { $_ -split "," } | Where-Object { $_ -ne "" })
foreach ($part in $Only) {
    if (@("baker", "bevy", "godot", "ground", "history", "m1", "m2", "p5", "preset", "stages", "volume") -notcontains $part) {
        throw "-Only takes baker, bevy, godot, ground, history, m1, m2, p5, preset, stages and volume, not $part"
    }
}
if ($Only -contains "p5" -and $IntegratedGpu -lt 0) {
    throw "-Only p5 needs -IntegratedGpu, the integrated GPU's index, which godot --verbose prints"
}
if ($Apis.Count -eq 0) {
    if ($OnWindows) { $Apis = @("vulkan", "d3d12") } else { $Apis = @("vulkan") }
}
foreach ($api in $Apis) {
    if ($api -ne "vulkan" -and $api -ne "d3d12") { throw "-Apis takes vulkan and d3d12, not $api" }
}

$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Results = Join-Path $Repo "measurements/$Stamp"
$Logs = Join-Path $Results "logs"
New-Item -ItemType Directory -Force -Path $Logs | Out-Null
$Failures = New-Object System.Collections.Generic.List[string]
$SharedMachine = (-not $OnWindows) -and [bool](Get-Command nvidia-smi -ErrorAction SilentlyContinue)
# A desktop session's own drawing stays under this.
$IdleGpuPercent = 5

function Say([string]$Message) {
    Write-Host "measure: $Message"
}

# Runs a program with its output going to a log (and the terminal); records a failure by name.
function Invoke-Logged([string]$Name, [string]$Program, [string[]]$Arguments) {
    $log = Join-Path $Logs "$Name.log"
    Say "$Name"
    # A program that is not there, a build that never made it, would leave the last command's exit
    # code standing, and the run would pass with no data.
    if (-not (Get-Command $Program -ErrorAction SilentlyContinue)) {
        $Failures.Add("$Name ($Program not found)")
        Say "$Name failed: $Program not found"
        return 1
    }
    $previous = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    $global:LASTEXITCODE = $null
    & $Program @Arguments 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log | Out-Null
    $code = if ($null -eq $LASTEXITCODE) { 1 } else { $LASTEXITCODE }
    $ErrorActionPreference = $previous
    if ($code -ne 0) {
        $Failures.Add("$Name (exit $code, see logs/$Name.log)")
        Say "$Name failed with exit code $code"
    }
    return $code
}

function Invoke-Checked([string]$Name, [string]$Program, [string[]]$Arguments) {
    if ((Invoke-Logged $Name $Program $Arguments) -ne 0) {
        throw "$Name failed; see $(Join-Path $Logs "$Name.log")"
    }
}

# How long anything on the machine has waited for the disk since it started, in microseconds.
function Get-DiskWait {
    return [double]((Get-Content /proc/pressure/io -TotalCount 1) -split "total=")[1]
}

# What other programs use of the GPU (its busiest of five samples) and of the CPU over five seconds, in
# percent of the whole machine, and the percent of that time something waited for the disk. Meaningful
# only while nothing of this script runs.
function Get-OthersLoad {
    $clock = [Diagnostics.Stopwatch]::StartNew()
    $waited = Get-DiskWait
    $before = (Get-Content /proc/stat -TotalCount 1) -split "\s+"
    $gpu = 0
    foreach ($sample in 1..5) {
        $now = [int](nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | Select-Object -First 1)
        $gpu = [math]::Max($gpu, $now)
        Start-Sleep -Seconds 1
    }
    $after = (Get-Content /proc/stat -TotalCount 1) -split "\s+"
    $disk = (Get-DiskWait) - $waited
    $spanMs = $clock.Elapsed.TotalMilliseconds
    # Fields 1 to 8 are user, nice, system, idle, iowait, irq, softirq and steal; 4 and 5 are not busy.
    $all = 0.0; $free = 0.0
    foreach ($field in 1..8) {
        $spent = [double]$after[$field] - [double]$before[$field]
        $all += $spent
        if ($field -eq 4 -or $field -eq 5) { $free += $spent }
    }
    return @{ Gpu = $gpu; Cpu = [int](100 * ($all - $free) / $all); Disk = [int](100 * $disk / 1000 / $spanMs) }
}

# Runs one measurement, on a shared machine once the GPU is idle, and records what others used.
function Invoke-Measured([string]$Name, [string]$Program, [string[]]$Arguments) {
    if (-not $SharedMachine) { return Invoke-Logged $Name $Program $Arguments }
    $deadline = (Get-Date).AddMinutes($WaitMinutes)
    $before = Get-OthersLoad
    while ($before.Gpu -gt $IdleGpuPercent -and (Get-Date) -lt $deadline) {
        Say "$Name waits: others use $($before.Gpu) % of the GPU"
        Start-Sleep -Seconds 15
        $before = Get-OthersLoad
    }
    $code = Invoke-Logged $Name $Program $Arguments
    # nvidia-smi averages over up to a second, which would still count the run itself.
    Start-Sleep -Seconds 2
    $after = Get-OthersLoad
    $verdict = if ([math]::Max($before.Gpu, $after.Gpu) -le $IdleGpuPercent) { "quiet" } else { "busy" }
    Add-Content (Join-Path $Results "load.txt") ("${Name}: GPU $verdict, others used $($before.Gpu) % before and $($after.Gpu) % after, " +
        "and $($before.Cpu) % and $($after.Cpu) % of the CPU; something waited for the disk $($before.Disk) % and $($after.Disk) % of the time")
    return $code
}

# --- The machine -------------------------------------------------------------------------------

$system = New-Object System.Collections.Generic.List[string]
$system.Add("date: $(Get-Date -Format o)")
$system.Add("commit: $(git -C $Repo rev-parse HEAD)")
$system.Add("uncommitted changes: $((git -C $Repo status --short | Measure-Object).Count)")
$system.Add("rustc: $(rustc --version)")
if ($OnWindows) {
    $os = Get-CimInstance Win32_OperatingSystem
    $system.Add("os: $($os.Caption) $($os.Version)")
    foreach ($cpu in Get-CimInstance Win32_Processor) { $system.Add("cpu: $($cpu.Name)") }
    $system.Add("memory: $([math]::Round($os.TotalVisibleMemorySize / 1MB, 1)) GB")
    foreach ($gpu in Get-CimInstance Win32_VideoController) {
        $system.Add("gpu: $($gpu.Name), driver $($gpu.DriverVersion) ($($gpu.DriverDate))")
    }
} else {
    $system.Add("os: $(uname -srm)")
    $system.Add("cpu: $((Get-Content /proc/cpuinfo | Select-String '^model name' | Select-Object -First 1).ToString().Split(':')[1].Trim())")
    if ($SharedMachine) { $system.Add("gpu: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)") }
}

# --- Godot -------------------------------------------------------------------------------------

if ($Godot -eq "") {
    if (-not $OnWindows) { throw "give -Godot: the script downloads Godot only on Windows" }
    $godotDir = Join-Path $BuildDir "godot-$GodotVersion"
    $Godot = Join-Path $godotDir "Godot_v$GodotVersion-stable_win64_console.exe"
    if (-not (Test-Path $Godot)) {
        New-Item -ItemType Directory -Force -Path $godotDir | Out-Null
        $zip = Join-Path $godotDir "godot.zip"
        $url = "https://github.com/godotengine/godot/releases/download/$GodotVersion-stable/Godot_v$GodotVersion-stable_win64.exe.zip"
        Say "downloading Godot $GodotVersion"
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
        Expand-Archive -Path $zip -DestinationPath $godotDir -Force
        Remove-Item $zip
    }
}
if (-not (Test-Path $Godot)) { throw "no Godot at $Godot" }
$system.Add("godot: $((& $Godot --version 2>&1 | Select-Object -Last 1).ToString())")
$system | Set-Content (Join-Path $Results "system.txt")

# --- Build -------------------------------------------------------------------------------------

if ($env:CARGO_TARGET_DIR) {
    $Targets = @{ root = $env:CARGO_TARGET_DIR; godot = $env:CARGO_TARGET_DIR; bevy = $env:CARGO_TARGET_DIR }
} else {
    $Targets = @{
        root  = Join-Path $BuildDir "target/wave_forge"
        godot = Join-Path $BuildDir "target/wave_forge_godot"
        bevy  = Join-Path $BuildDir "target/wave_forge_bevy"
    }
}
if ($OnWindows) {
    $Library = "wave_forge_godot.dll"; $FrameTimes = "frame_times.exe"; $WgpuFrameTimes = "wgpu_frame_times.exe"
} else {
    $Library = "libwave_forge_godot.so"; $FrameTimes = "frame_times"; $WgpuFrameTimes = "wgpu_frame_times"
}

# Puts what a Godot project in this repository loads next to it: the extension, the city rule set,
# the city's module models, and the extension list the editor would write; for the repository's own
# project also the valley pack, the continent's pack, cultures and history, and the addon's presets
# and its city kit's rule set, as wave_forge_godot/prepare.sh puts them.
function Initialize-GodotProject([string]$Project, [bool]$Valley) {
    $bin = Join-Path $Project "bin"
    New-Item -ItemType Directory -Force -Path $bin | Out-Null
    Copy-Item (Join-Path $Targets.godot "release/$Library") $bin -Force
    Copy-Item (Join-Path $Repo "examples/city.ron") (Join-Path $Project "city.ron") -Force
    if ($Valley) {
        Copy-Item (Join-Path $Repo "examples/valley.world.ron") (Join-Path $Project "valley.world.ron") -Force
        $continent = Join-Path $Project "continent"
        New-Item -ItemType Directory -Force -Path (Join-Path $continent "cultures") | Out-Null
        foreach ($file in @("continent.world.ron", "history.json")) {
            Copy-Item (Join-Path $Repo "examples/continent/$file") (Join-Path $continent $file) -Force
        }
        Copy-Item (Join-Path $Repo "examples/continent/cultures/*.ron") (Join-Path $continent "cultures") -Force
        $addon = Join-Path $Project "addons/wave_forge"
        $presets = Join-Path $addon "presets"
        New-Item -ItemType Directory -Force -Path $presets | Out-Null
        Copy-Item (Join-Path $Repo "examples/presets/*.world.ron") $presets -Force
        Copy-Item (Join-Path $Repo "wave_forge_godot/presets/*.tscn") $presets -Force
        Copy-Item (Join-Path $Repo "examples/city.ron") (Join-Path $addon "city/city.ron") -Force
    }
    $env:CARGO_TARGET_DIR = $Targets.root
    Invoke-Checked "export-models-$(Split-Path $Project -Leaf)" "cargo" @(
        "run", "--quiet", "--release", "--manifest-path", (Join-Path $Repo "Cargo.toml"),
        "-p", "wfc-devtools", "--bin", "wfc-export-models", "--", "--out", (Join-Path $Project "models"))
    $dotGodot = Join-Path $Project ".godot"
    New-Item -ItemType Directory -Force -Path $dotGodot | Out-Null
    Set-Content -Path (Join-Path $dotGodot "extension_list.cfg") -Value "res://wave_forge.gdextension"
}

# Installs the extension and the Wave Forge addon, with its presets and city kit as the repository's
# own project holds them, in an example project, as wave_forge_godot/install.sh does.
function Initialize-Example([string]$Project) {
    $bin = Join-Path $Project "bin"
    New-Item -ItemType Directory -Force -Path $bin | Out-Null
    Copy-Item (Join-Path $Targets.godot "release/$Library") $bin -Force
    $addons = Join-Path $Project "addons"
    New-Item -ItemType Directory -Force -Path $addons | Out-Null
    $addon = Join-Path $addons "wave_forge"
    if (Test-Path $addon) { Remove-Item -Recurse -Force $addon }
    Copy-Item -Recurse (Join-Path $GodotProject "addons/wave_forge") $addon
    $dotGodot = Join-Path $Project ".godot"
    New-Item -ItemType Directory -Force -Path $dotGodot | Out-Null
    Set-Content -Path (Join-Path $dotGodot "extension_list.cfg") -Value "res://wave_forge.gdextension"
}

$GodotProject = Join-Path $Repo "wave_forge_godot/godot"
$HistoryProject = Join-Path $Repo "examples/history"
$NewWorld = Join-Path $Repo "examples/new_world"
if (-not $SkipBuild) {
    $env:CARGO_TARGET_DIR = $Targets.godot
    Invoke-Checked "build-godot" "cargo" @("build", "--release", "--manifest-path", (Join-Path $Repo "wave_forge_godot/Cargo.toml"))
    Initialize-GodotProject $GodotProject $true
    Initialize-GodotProject $HistoryProject $false
    Initialize-Example $NewWorld
    # The new world's continent, memory reading and walker, as its prepare.sh copies them.
    $continent = Join-Path $NewWorld "continent"
    if (Test-Path $continent) { Remove-Item -Recurse -Force $continent }
    Copy-Item -Recurse (Join-Path $GodotProject "continent") $continent
    foreach ($file in @("continent.tscn", "continent.gd", "peak_memory.gd", "walker.tscn", "walker.gd")) {
        Copy-Item (Join-Path $GodotProject $file) (Join-Path $NewWorld $file) -Force
    }
    $kits = Join-Path $NewWorld "continent_kits"
    if (Test-Path $kits) { Remove-Item -Recurse -Force $kits }
    if (Test-Path (Join-Path $GodotProject "continent_kits")) {
        Copy-Item -Recurse (Join-Path $GodotProject "continent_kits") $kits
    }
    if ($Only -contains "bevy") {
        $env:CARGO_TARGET_DIR = $Targets.bevy
        Invoke-Checked "build-bevy" "cargo" @("build", "--release", "--example", "frame_times", "--example", "wgpu_frame_times", "--manifest-path", (Join-Path $Repo "wave_forge_bevy/Cargo.toml"))
    }
}
Remove-Item Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue

# --- Measure -----------------------------------------------------------------------------------

$seconds = "$Seconds"
$ContinentWorld = Join-Path $BuildDir "continent_world"
$Baked = $false
if ($Only -contains "m1") {
    # A bake from nothing each time: one resumed from an earlier run's directory would time less.
    if (Test-Path $ContinentWorld) { Remove-Item -Recurse -Force $ContinentWorld }
    $Baked = (Invoke-Measured "m1-world-run" $Godot @("--headless", "--path", $GodotProject, "--script", "measure_world_run.gd",
        "--", "--directory", $ContinentWorld, "--out", (Join-Path $Results "m1.txt"))) -eq 0
}
if ($Only -contains "m2") {
    [void](Invoke-Measured "m2-new-world" $Godot @("--headless", "--path", $NewWorld, "--script", "measure.gd",
        "--", "--out", (Join-Path $Results "m2.txt")))
}
foreach ($api in $Apis) {
    if ($Only -contains "bevy") {
        # wgpu names Direct3D 12 dx12.
        if ($api -eq "d3d12") { $env:WGPU_BACKEND = "dx12" } else { $env:WGPU_BACKEND = "vulkan" }
        $bevy = Join-Path $Targets.bevy "release/examples/$FrameTimes"
        $out = Join-Path $Results "bevy.txt"
        $runs = @(
            @("shared", "4.2", ""), @("own", "4.2", ""),
            @("shared", "30", ""), @("own", "30", ""),
            @("shared", "30", "16"), @("shared", "30", "4"))
        foreach ($run in $runs) {
            $arguments = @("--device", $run[0], "--speed", $run[1], "--seconds", $seconds, "--out", $out)
            $name = "bevy-$api-$($run[0])-$($run[1])"
            if ($run[2] -ne "") {
                $arguments += @("--max-batch", $run[2])
                $name += "-batch$($run[2])"
            }
            [void](Invoke-Measured $name $bevy $arguments)
        }
        $bare = Join-Path $Targets.bevy "release/examples/$WgpuFrameTimes"
        [void](Invoke-Measured "bevy-$api-bare" $bare @("--seconds", $seconds, "--out", $out))
        Remove-Item Env:WGPU_BACKEND -ErrorAction SilentlyContinue
    }
    $renderer = @("--rendering-driver", $api, "--rendering-method", "forward_plus")
    if ($Only -contains "godot") {
        foreach ($speed in @("4.2", "30")) {
            [void](Invoke-Measured "godot-city-$api-$speed" $Godot (@("--path", $GodotProject) + $renderer + @(
                "--script", "measure_city.gd", "--", "--speed", $speed, "--seconds", $seconds,
                "--out", (Join-Path $Results "godot_city.txt"))))
        }
    }
    if ($Baked) {
        [void](Invoke-Measured "m1-playback-$api" $Godot (@("--path", $GodotProject) + $renderer + @(
            "--script", "measure_playback.gd", "--", "--directory", $ContinentWorld, "--seconds", $seconds,
            "--out", (Join-Path $Results "m1.txt"))))
    }
    if ($Only -contains "preset") {
        [void](Invoke-Measured "preset-city-$api" $Godot (@("--path", $GodotProject) + $renderer + @(
            "--script", "measure_city_preset.gd", "--", "--seconds", $seconds, "--out", (Join-Path $Results "preset.txt"))))
        [void](Invoke-Measured "preset-view-$api" $Godot (@("--path", $GodotProject) + $renderer + @(
            "--script", "measure_view.gd", "--", "--seconds", $seconds, "--out", (Join-Path $Results "preset.txt"))))
        # P6: the islands preset's preview showing a changed parameter, its near stages alone and
        # with its far ground.
        foreach ($mode in @("near", "far")) {
            $arguments = @("--path", $GodotProject) + $renderer + @("--script", "measure_preview.gd", "--",
                "--out", (Join-Path $Results "preset.txt"))
            if ($mode -eq "far") { $arguments += "--far" }
            [void](Invoke-Measured "preset-preview-$mode-$api" $Godot $arguments)
        }
    }
    if ($Only -contains "p5") {
        [void](Invoke-Measured "p5-$api" $Godot (@("--path", $GodotProject, "--gpu-index", "$IntegratedGpu") + $renderer + @(
            "--script", "measure_city_preset.gd", "--", "--reduced", "--seconds", $seconds, "--out", (Join-Path $Results "p5.txt"))))
    }
    if ($Only -contains "ground") {
        foreach ($script in @("render_ground", "render_lods", "render_far")) {
            $name = "godot-$script-$api"
            [void](Invoke-Measured $name $Godot (@("--path", $GodotProject) + $renderer + @("--script", "$script.gd")))
            # The pictures a script saved, named in its output.
            foreach ($line in Get-Content (Join-Path $Logs "$name.log")) {
                foreach ($match in [regex]::Matches($line, "saved (\S+\.png)")) {
                    $picture = $match.Groups[1].Value
                    if (Test-Path $picture) {
                        Copy-Item $picture (Join-Path $Results "$name-$(Split-Path $picture -Leaf)") -Force
                    }
                }
            }
        }
        foreach ($grass in @("2 24 full", "3 24 thin", "4 24 thin")) {
            $name = "godot-measure_grass-$($grass -replace ' ', '-')-$api"
            [void](Invoke-Measured $name $Godot (@("--path", $GodotProject) + $renderer + @(
                "--resolution", "1920x1080", "--script", "measure_grass.gd", "--") + ($grass -split ' ')))
        }
        foreach ($view in @("oblique", "top")) {
            [void](Invoke-Measured "godot-measure_far-$view-$api" $Godot (@("--path", $GodotProject) + $renderer + @(
                "--resolution", "1920x1080", "--script", "measure_far.gd", "--", $view)))
        }
    }
}
if ($Only -contains "history") {
    foreach ($attempt in @("first", "second")) {
        [void](Invoke-Measured "history-$attempt" $Godot @("--headless", "--path", $HistoryProject, "--script", "check.gd"))
    }
    # P3: into the small city preset with no kernels cached, then with what that run cached.
    $FirstPlayKernels = Join-Path $BuildDir "first-play-kernels"
    Remove-Item -Recurse -Force $FirstPlayKernels -ErrorAction SilentlyContinue
    foreach ($attempt in @("cold", "cached")) {
        # NVIDIA's Linux driver keeps what it compiled across processes, so a cold run turns that off.
        if ($attempt -eq "cold") { $env:__GL_SHADER_DISK_CACHE = "0" }
        [void](Invoke-Measured "first-play-$attempt" $Godot @("--headless", "--path", $GodotProject, "--script", "measure_first_play.gd",
            "--", "--kernels", $FirstPlayKernels, "--out", (Join-Path $Results "p3.txt")))
        Remove-Item Env:__GL_SHADER_DISK_CACHE -ErrorAction SilentlyContinue
    }
}

if ($Only -contains "volume") {
    foreach ($run in 1..3) {
        [void](Invoke-Measured "volume-$run" $Godot @("--headless", "--path", $GodotProject, "--script", "measure_volume.gd",
            "--", "--speed", "4.2", "--seconds", $seconds))
    }
}

if ($Only -contains "stages") {
    $env:CARGO_TARGET_DIR = $Targets.root
    [void](Invoke-Logged "golden-stages" "cargo" @("test", "--release", "--manifest-path", (Join-Path $Repo "Cargo.toml"), "--test", "golden_stages"))
    [void](Invoke-Measured "interactive-edit" "cargo" @("test", "--release", "--manifest-path", (Join-Path $Repo "Cargo.toml"), "--test", "interactive_edit", "--", "--ignored", "--nocapture"))
    [void](Invoke-Measured "continent" "cargo" @("test", "--release", "--manifest-path", (Join-Path $Repo "Cargo.toml"), "-p", "wfc-devtools", "--test", "continent", "--", "--ignored", "--nocapture", "--test-threads", "1"))
    Remove-Item Env:CARGO_TARGET_DIR -ErrorAction SilentlyContinue
}

if ($Only -contains "baker") {
    # Godot's shader baker (#277): the demo scene's first seconds in an export whose shaders are
    # baked and in one whose are not, alternating, each run cold three times.
    if ($OnWindows) {
        $templates = Join-Path $env:APPDATA "Godot/export_templates/$GodotVersion.stable"
        $template = "windows_release_x86_64.exe"; $platform = "Windows"; $executable = "first_frames.exe"
        $userData = Join-Path $env:APPDATA "Godot/app_userdata/wave_forge_first_frames"
    } else {
        $templates = Join-Path $HOME ".local/share/godot/export_templates/$GodotVersion.stable"
        $template = "linux_release.x86_64"; $platform = "Linux"; $executable = "first_frames.x86_64"
        $userData = Join-Path $HOME ".local/share/godot/app_userdata/wave_forge_first_frames"
    }
    if (-not (Test-Path (Join-Path $templates $template))) {
        $tpz = Join-Path $BuildDir "Godot_v$GodotVersion-stable_export_templates.tpz"
        if (-not (Test-Path $tpz)) {
            Say "downloading Godot $GodotVersion's export templates (1.2 GB)"
            [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
            Invoke-WebRequest -Uri "https://github.com/godotengine/godot/releases/download/$GodotVersion-stable/Godot_v$GodotVersion-stable_export_templates.tpz" -OutFile $tpz -UseBasicParsing
        }
        New-Item -ItemType Directory -Force -Path $templates | Out-Null
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $archive = [IO.Compression.ZipFile]::OpenRead($tpz)
        try {
            foreach ($name in @($template, "version.txt")) {
                [IO.Compression.ZipFileExtensions]::ExtractToFile($archive.GetEntry("templates/$name"), (Join-Path $templates $name), $true)
            }
        } finally { $archive.Dispose() }
    }
    foreach ($kind in @("unbaked", "baked")) {
        $dir = Join-Path $BuildDir "first_frames/$kind"
        if (Test-Path $dir) { Remove-Item -Recurse -Force $dir }
        New-Item -ItemType Directory -Force -Path $dir | Out-Null
        # Not headless: the baker bakes only under a renderer with a rendering device.
        [void](Invoke-Logged "baker-export-$kind" $Godot @("--path", $GodotProject, "--export-release", "$platform $kind", (Join-Path $dir $executable)))
    }
    $out = Join-Path $Results "baker.txt"
    # Cold for the driver too: NVIDIA's on Linux keeps what it compiled across processes.
    $env:__GL_SHADER_DISK_CACHE = "0"
    foreach ($round in 1..3) {
        foreach ($kind in @("unbaked", "baked")) {
            # Cold: nothing Godot cached from an earlier run, shaders or pipelines.
            if (Test-Path $userData) { Remove-Item -Recurse -Force $userData }
            [void](Invoke-Measured "baker-$kind-$round" (Join-Path $BuildDir "first_frames/$kind/$executable") @("--resolution", "1920x1080", "--", "--label", $kind, "--out", $out))
        }
    }
    Remove-Item Env:__GL_SHADER_DISK_CACHE -ErrorAction SilentlyContinue
}

# --- Summary -----------------------------------------------------------------------------------

$summary = New-Object System.Collections.Generic.List[string]
$summary.AddRange([string[]](Get-Content (Join-Path $Results "system.txt")))
foreach ($file in @("load.txt", "baker.txt", "bevy.txt", "godot_city.txt", "m1.txt", "m2.txt", "preset.txt", "p3.txt", "p5.txt")) {
    $path = Join-Path $Results $file
    if (Test-Path $path) { $summary.Add(""); $summary.AddRange([string[]](Get-Content $path)) }
}
foreach ($log in Get-ChildItem $Logs -Filter "*.log") {
    foreach ($line in Get-Content $log.FullName) {
        if ($line -match "^(render_ground|render_lods|render_far|measure_grass|measure_far|check|measure_volume): ") { $summary.Add("$($log.BaseName): $line") }
    }
}
$summary.Add("")
if ($Failures.Count -eq 0) { $summary.Add("every run passed") }
else { $summary.Add("failed:"); $summary.AddRange($Failures) }
$summary | Set-Content (Join-Path $Results "summary.txt")

$zip = "$Results.zip"
Compress-Archive -Path (Join-Path $Results "*") -DestinationPath $zip -Force
Say "results in $Results"
Say "send $zip"
if ($Failures.Count -gt 0) {
    Say "$($Failures.Count) runs failed: $($Failures -join '; ')"
    exit 1
}
