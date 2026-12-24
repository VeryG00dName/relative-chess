param([int]$Port = 8787, [string]$Model = '')
$ErrorActionPreference = 'Stop'
$taskWslOutput = wsl.exe -d Ubuntu --exec wslpath -u $PSScriptRoot.Replace('\', '/')
if ($LASTEXITCODE -ne 0) { throw 'Could not find this project in Ubuntu WSL.' }
$taskLinuxPath = ($taskWslOutput -join "`n").Trim()
$taskArguments = @('--port', $Port.ToString())
if ($Model) { $taskArguments += @('--model', $Model) }
wsl.exe -d Ubuntu --exec bash "$taskLinuxPath/scripts/run.sh" @taskArguments
exit $LASTEXITCODE
