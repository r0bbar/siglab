# TaskStart.ps1 - thin wrapper that delegates to PreToolUse.py (Python).
# Cline lifecycle hook: TaskStart (recall/retain section lives in
# PreToolUse.py -> TASKSTART RECALL SECTION). Windows only runs
# <HookName>.ps1, hence this file.
$ErrorActionPreference = "SilentlyContinue"
$py = Join-Path $PSScriptRoot "PreToolUse.py"

$inputJson = [Console]::In.ReadToEnd()
if ([string]::IsNullOrWhiteSpace($inputJson)) { exit 0 }

$output = $inputJson | & python "$py" 2>$null
if ($output) { Write-Output $output }
exit 0
