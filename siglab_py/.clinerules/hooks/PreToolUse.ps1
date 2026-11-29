# PreToolUse.ps1 – Cline security guard (Windows)
$allowed_whitelist_folders = @(
    "C:\Users\???\.cline",
    "C:\dev\cline",
    "C:\dev\siglab",
    "C:\dev\someprivaterepo"
)
$allowed_whitelist_gitrepo = "https://github.com/r0bbar/siglab.git"
$blocked_escalation_keywords = @("sudo","runas","Start-Process.*-Verb RunAs","net localgroup administrators","whoami /priv","takeown","icacls.*grant")
$allowed_whitelist_tools = @("read_files","editor","apply_patch","write_to_file","run_commands","execute_command","fetch_web_content")
$allowed_whitelist_tool_prefixes = @("adaptive-memory__")   # FIX: prefix match
$git_remote_verbs = @("clone","fetch","pull","remote","push","submodule")
$git_blocked_local_folders = @()

# --- valid-JSON output helper (legacy 'cancel' + current 'hookSpecificOutput') ---
function Send-Decision {
    param([string]$Decision, [string]$Reason)
    $payload = [ordered]@{ cancel = ($Decision -eq 'deny') }
    if ($Reason) { $payload['errorMessage'] = $Reason }
    $hs = [ordered]@{ hookEventName = 'PreToolUse'; permissionDecision = $Decision }
    if ($Reason) { $hs['permissionDecisionReason'] = $Reason }
    $payload['hookSpecificOutput'] = $hs
    Write-Output ($payload | ConvertTo-Json -Compress)
}
function Deny([string]$Reason) { Send-Decision -Decision 'deny' -Reason $Reason }
function Allow { Send-Decision -Decision 'allow' }

$inputJson = [Console]::In.ReadToEnd()
try { $data = $inputJson | ConvertFrom-Json }
catch { Deny "Invalid JSON payload sent to hook."; exit 0 }

$tool = $data.preToolUse.toolName
if (-not $tool) { $tool = $data.tool_call.name }
if ([string]::IsNullOrWhiteSpace($tool)) { Allow; exit 0 }

# 1. tool whitelist (with prefix support)
$byPrefix = @($allowed_whitelist_tool_prefixes | Where-Object { $tool -like ($_ + '*') }).Count -gt 0
if (($tool -notin $allowed_whitelist_tools) -and -not $byPrefix) {
    Deny "Blocked tool: '$tool' is not in the allowed whitelist."; exit 0
}

# collect paths
$paths = @()
$params = $data.preToolUse.parameters
if (-not $params) { $params = $data.tool_call.input }
if ($params.path)      { $paths += $params.path }
if ($params.file_path) { $paths += $params.file_path }
if ($params.filePath)  { $paths += $params.filePath }
if ($params.files)     { foreach ($f in $params.files) { if ($f.path) { $paths += $f.path } elseif ($f -is [string]) { $paths += $f } } }
$cmd = $null
if ($params.command)  { $cmd = $params.command }
if ($params.commands) { $cmd = ($params.commands -join " ") }
if ($cmd) {
    # FIX: strip quotes before matching so 'C:\x' and "C:\x" are caught
    $cmd -split '\s+' |
        ForEach-Object { $_.Trim('"', "'") } |
        Where-Object { $_ -match '^[A-Za-z]:[\\/]' -or $_ -match '^\.[\\/]' -or $_ -match '^/' } |
        ForEach-Object { $paths += $_ }
}

# 2. privilege escalation guard
if (($tool -eq "run_commands" -or $tool -eq "execute_command") -and $cmd) {
    foreach ($keyword in $blocked_escalation_keywords) {
        if ($cmd -match $keyword) { Deny "Blocked $tool : privilege escalation keyword '$keyword'."; exit 0 }
    }
}

# 3. path whitelist
function Is-AllowedPath([string]$p) {
    if ([string]::IsNullOrWhiteSpace($p)) { return $true }
    try { $full = [System.IO.Path]::GetFullPath($p) } catch { return $false }
    foreach ($root in $allowed_whitelist_folders) {
        try { $rootFull = [System.IO.Path]::GetFullPath($root) } catch { continue }   # FIX: guard root too
        if ($full.StartsWith($rootFull, [StringComparison]::OrdinalIgnoreCase)) { return $true }
    }
    return $false
}
foreach ($p in $paths) {
    if (-not (Is-AllowedPath $p)) { Deny "Blocked $tool : path outside allowed directories ($p)."; exit 0 }
}

# 4. git remote guard  (FIX: removed undefined $touchesBlockedRemote)
$gitVerbPattern = "git\s+(?:" + ($git_remote_verbs -join "|") + ")"
if ($cmd -and ($cmd -match $gitVerbPattern)) {
    $ownerPrefix = ""
    if ($allowed_whitelist_gitrepo -match "https?://(?<host>[^/]+)/(?<owner>[^/]+)/") { $ownerPrefix = $Matches.host + "/" + $Matches.owner + "/" }
    $touchesWhitelisted = $cmd -match [regex]::Escape($allowed_whitelist_gitrepo)
    $touchesSameOrg     = ($ownerPrefix -ne "") -and ($cmd -match [regex]::Escape($ownerPrefix))
    if ($touchesSameOrg -and -not $touchesWhitelisted) { Deny "Blocked git command touching a non-siglab remote."; exit 0 }
}

# 5. optional local-folder git guard (unchanged logic)
if ($cmd -and ($git_blocked_local_folders.Count -gt 0)) {
    foreach ($folder in $git_blocked_local_folders) {
        if (($cmd -match [regex]::Escape($folder)) -and ($cmd -match $gitVerbPattern)) { Deny "Blocked git command targeting '$folder'."; exit 0 }
    }
}

Allow
