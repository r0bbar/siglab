# PreToolUse.ps1 – Cline security guard (Windows)
# Place in .clinerules\hooks\PreToolUse.ps1 or Documents\Cline\Hooks\PreToolUse.ps1

# ================= Configuration =================

# Cline: Only access folders (and subfolders) below, do NOT access any other folders.
$allowed_whitelist_folders = @(
	"C:\Users\???\.cline",
	"C:\dev\cline",
    "C:\dev\siglab",
    "C:\dev\otherbacktests"
)

# Cline: Only access below git repo, do NOT access any other repo.
$allowed_whitelist_gitrepo = "https://github.com/r0bbar/siglab.git"

# Keywords that typically indicate privilege escalation or elevated execution
$blocked_escalation_keywords = @(
    "sudo",           
    "runas",          
    "Start-Process.*-Verb RunAs", 
    "net localgroup administrators", 
    "whoami /priv",   
    "takeown",        
    "icacls.*grant"   
)

# Define allowed tools (whitelist). If Cline attempts to call a tool not on this list, it will be blocked.
$allowed_whitelist_tools = @(
    "read_files",
	"search_codebase",
    "editor",           
    "apply_patch",      
    "write_to_file",    
    "run_commands",     
    "execute_command",
	"fetch_web_content",
	"adaptive-memory__*"
)

# Git verbs that can touch a remote; commands containing one of these are scanned.
$git_remote_verbs = @("clone", "fetch", "pull", "remote", "push", "submodule")

# Local folder names (last path segment) inside which git remote operations are blocked.
$git_blocked_local_folders = @()

# ================= Input Parsing =================

$inputJson = [Console]::In.ReadToEnd()
try {
    $data = $inputJson | ConvertFrom-Json
} catch {
    # FAIL-CLOSED: If JSON is malformed, block the tool to be safe.
    Write-Output '{"cancel":true,"errorMessage":"Blocked: Invalid JSON payload sent to hook."}'
    exit 0
}

$tool = $data.preToolUse.toolName
if (-not $tool) { $tool = $data.tool_call.name }

# If tool is null/empty, let it pass to avoid breaking Cline's internal non-tool messages
if ([string]::IsNullOrWhiteSpace($tool)) {
    Write-Output '{"cancel":false}'
    exit 0
}

# ---- 1. Tool Whitelist Check (Hard block if not allowed) ----
if ($tool -notin $allowed_whitelist_tools) {
    $msg = "Blocked tool: '$tool' is not in the allowed whitelist."
    Write-Output ("{`"cancel`":true,`"errorMessage`":`"$msg`"}")
    exit 0
}

# Collect candidate paths from the tool parameters
$paths = @()
$params = $data.preToolUse.parameters
if (-not $params) { $params = $data.tool_call.input }

if ($params.path)      { $paths += $params.path }
if ($params.file_path) { $paths += $params.file_path }
if ($params.filePath)  { $paths += $params.filePath }
if ($params.files) {
    foreach ($f in $params.files) {
        if ($f.path) { $paths += $f.path }
        elseif ($f -is [string]) { $paths += $f }
    }
}

# Scan command strings for obvious paths / git URLs
$cmd = $null
if ($params.command)  { $cmd = $params.command }
if ($params.commands) { $cmd = ($params.commands -join " ") }

if ($cmd) {
    # crude path extraction
    $cmd -split '\s+' | Where-Object { $_ -match '^[A-Za-z]:\\' -or $_ -match '^\.\\' -or $_ -match '^/' } | ForEach-Object { $paths += $_ }
}

# ---- 2. Privilege Escalation Guard ----
if ($tool -eq "run_commands" -or $tool -eq "execute_command") {
    if ($cmd) {
        foreach ($keyword in $blocked_escalation_keywords) {
            if ($cmd -match $keyword) {
                $msg = "Blocked $tool : command contains privilege escalation keyword '$keyword'. Command: $cmd"
                Write-Output ("{`"cancel`":true,`"errorMessage`":`"$msg`"}")
                exit 0
            }
        }
    }
}

# ---- 3. Path whitelist check ----
function Is-AllowedPath([string]$p) {
    if ([string]::IsNullOrWhiteSpace($p)) { return $true }
    try {
        $full = [System.IO.Path]::GetFullPath($p)
    } catch {
        return $false # Block invalid paths
    }
    
    foreach ($root in $allowed_whitelist_folders) {
        $rootFull = [System.IO.Path]::GetFullPath($root)
        if ($full.StartsWith($rootFull, [StringComparison]::OrdinalIgnoreCase)) {
            return $true
        }
    }
    return $false
}

foreach ($p in $paths) {
    if (-not (Is-AllowedPath $p)) {
        $msg = "Blocked $tool : path outside allowed directories ($p). Only $($allowed_whitelist_folders -join ' and ') are permitted."
        Write-Output ("{`"cancel`":true,`"errorMessage`":`"$msg`"}")
        exit 0
    }
}

# ---- 4. Git remote / private-repo guard ----
$gitVerbPattern = "git\s+(?:" + ($git_remote_verbs -join "|") + ")"
if ($cmd -and ($cmd -match $gitVerbPattern)) {
    # Derive the owner prefix (e.g., "github.com/r0bbar/") from the whitelisted repo URL
    $ownerPrefix = ""
    if ($allowed_whitelist_gitrepo -match "https?://(?<host>[^/]+)/(?<owner>[^/]+)/") {
        $ownerPrefix = $Matches.host + "/" + $Matches.owner + "/"
    }

    $touchesWhitelistedRepo = $cmd -match [regex]::Escape($allowed_whitelist_gitrepo)
    $touchesSameOrg        = ($ownerPrefix -ne "") -and ($cmd -match [regex]::Escape($ownerPrefix))

    if (($touchesSameOrg -and -not $touchesWhitelistedRepo) -or $touchesBlockedRemote) {
        $msg = "Blocked git command that appears to touch a non-siglab remote. Only $allowed_whitelist_gitrepo is allowed."
        Write-Output ("{`"cancel`":true,`"errorMessage`":`"$msg`"}")
        exit 0
    }
}

# ---- 5. Optional: block git remote operations inside specific local folders ----
if ($cmd -and ($git_blocked_local_folders.Count -gt 0)) {
    foreach ($folder in $git_blocked_local_folders) {
        if (($cmd -match [regex]::Escape($folder)) -and ($cmd -match $gitVerbPattern)) {
            $msg = "Blocked git command targeting local folder '$folder'."
            Write-Output ("{`"cancel`":true,`"errorMessage`":`"$msg`"}")
            exit 0
        }
    }
}

# All checks passed
Write-Output '{"cancel":false}'