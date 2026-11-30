# 启动一局实机对拍：把记录 mod 装进固定版本副本，在一个新的局目录里拷入固定档案并按清单核对，
# 然后不经 Steam 启动副本。游戏的全部用户数据写在局目录里，对拍记录写在局目录下的 record\。
#
# 用法（Windows 上的 PowerShell 7）：
#   pwsh -NoLogo -NoProfile -NonInteractive -File launch-recording.ps1 `
#       -GameDir <副本的游戏目录> -ProfileDir <neowmind-host write-profile 的输出目录> `
#       -ModDir <记录 mod 的构建输出目录> -RunDir <新的局目录>
# 脚本在网络路径上（例如从 WSL 的目录直接运行）时执行策略会拦，可另加 -ExecutionPolicy Bypass。
#
# 规则：
#   - 主程序集的 SHA-256 与宿主认的不符时不启动（值与 host/NeowMind.Host/GameIdentity.cs 相同）。
#   - 副本的 mods\ 里只能有记录 mod；有别的就不启动。
#   - 局目录必须是新的：一次启动只打一局，要重开就退出游戏、换一个新目录再启动。
#   - 不删除任何文件。

param(
    [Parameter(Mandatory)] [string] $GameDir,
    [Parameter(Mandatory)] [string] $ProfileDir,
    [Parameter(Mandatory)] [string] $ModDir,
    [Parameter(Mandatory)] [string] $RunDir
)
$ErrorActionPreference = 'Stop'

# 相对路径按调用者的当前目录展开。游戏以副本目录为工作目录启动，传给它的路径必须是绝对的。
$resolve = { param([string] $Path) $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path) }
$GameDir = & $resolve $GameDir
$ProfileDir = & $resolve $ProfileDir
$ModDir = & $resolve $ModDir
$RunDir = & $resolve $RunDir

$ExpectedMainAssemblySha256 = '3fb1fa1bf0249087b706a5d0f062a60579e2f5b08df4ee477ddd6f2607f654d5'
$ModId = 'NeowMindRecorder'

function Get-Sha256([string] $Path) {
    (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

# 1. 认副本
$mainAssembly = Join-Path $GameDir 'data_sts2_windows_x86_64\sts2.dll'
$actual = Get-Sha256 $mainAssembly
if ($actual -ne $ExpectedMainAssemblySha256) {
    throw "主程序集的 SHA-256 不符：期望 $ExpectedMainAssemblySha256，实际 $actual（$mainAssembly）"
}

# 2. 局目录要是新的
if (Test-Path -LiteralPath $RunDir) { throw "局目录已存在：$RunDir（每局要一个新的目录）" }

# 3. 装记录 mod：mods\ 里只能有它
$mods = Join-Path $GameDir 'mods'
New-Item -ItemType Directory -Force -Path $mods | Out-Null
$others = @(Get-ChildItem -LiteralPath $mods -Force | Where-Object { $_.Name -ne $ModId })
if ($others.Count -gt 0) { throw "mods 目录里除记录 mod 外还有：$($others.Name -join ', ')" }
$installed = Join-Path $mods $ModId
New-Item -ItemType Directory -Force -Path $installed | Out-Null
$modFiles = @("$ModId.dll", "$ModId.json")
foreach ($file in $modFiles) {
    Copy-Item -LiteralPath (Join-Path $ModDir $file) -Destination (Join-Path $installed $file) -Force
    if ((Get-Sha256 (Join-Path $ModDir $file)) -ne (Get-Sha256 (Join-Path $installed $file))) {
        throw "记录 mod 没有装好：$file"
    }
}
$extra = @(Get-ChildItem -LiteralPath $installed -Force | Where-Object { $modFiles -notcontains $_.Name })
if ($extra.Count -gt 0) { throw "记录 mod 的目录里有多余的文件：$($extra.Name -join ', ')" }

# 4. 拷入固定档案并按清单核对
$appdata = Join-Path $RunDir 'appdata'
New-Item -ItemType Directory -Path $RunDir | Out-Null
Copy-Item -LiteralPath (Join-Path $ProfileDir 'appdata') -Destination $RunDir -Recurse
$expected = Get-Content -LiteralPath (Join-Path $ProfileDir 'SHA256SUMS')
foreach ($line in $expected) {
    $hash, $rel = $line -split '  ', 2
    if ((Get-Sha256 (Join-Path $appdata $rel)) -ne $hash) { throw "档案副本与清单不符：$rel" }
}
$copied = @(Get-ChildItem -LiteralPath $appdata -Recurse -File).Count
if ($copied -ne $expected.Count) { throw "档案副本有 $copied 个文件，清单列了 $($expected.Count) 个" }
Copy-Item -LiteralPath (Join-Path $ProfileDir 'profile.json') -Destination (Join-Path $RunDir 'profile.json')
Copy-Item -LiteralPath (Join-Path $ProfileDir 'SHA256SUMS') -Destination (Join-Path $RunDir 'SHA256SUMS')

# 5. 启动。Start-Process 经 ShellExecute，游戏继承这个进程的环境变量。
$record = Join-Path $RunDir 'record'
$env:APPDATA = $appdata
$env:NEOWMIND_RECORD_DIR = $record
$proc = Start-Process -FilePath (Join-Path $GameDir 'SlayTheSpire2.exe') -WorkingDirectory $GameDir -PassThru `
    -ArgumentList @('--force-steam', 'off', '--log-file', "`"$(Join-Path $RunDir 'godot.log')`"")
Write-Output "LAUNCHED pid=$($proc.Id)"
Write-Output "appdata=$appdata"
Write-Output "record=$record"
Write-Output "mod_sha256=$(Get-Sha256 (Join-Path $installed "$ModId.dll"))"
