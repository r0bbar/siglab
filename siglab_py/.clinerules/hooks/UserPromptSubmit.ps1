# UserPromptSubmit.ps1 - thin wrapper that delegates to PreToolUse.py (Python).
# Cline lifecycle hook: UserPromptSubmit (preference-capture section lives in
# PreToolUse.py -> USERPROMPTSUBMIT CAPTURE SECTION). Windows only runs
# <HookName>.ps1, hence this file.
$ErrorActionPreference = "SilentlyContinue"
$py = Join-Path $PSScriptRoot "PreToolUse.py"

$inputJson = [Console]::In.ReadToEnd()
if ([string]::IsNullOrWhiteSpace($inputJson)) { exit 0 }

$output = $inputJson | & python "$py" 2>$null
if ($output) { Write-Output $output }
exit 0
