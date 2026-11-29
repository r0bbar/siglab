# PreToolUse.py - Cline security guard: four opt-in restrictions.
#   1. Folder whitelist        (paths must be under an allowed folder)
#   2. Git repo whitelist      (git remote verbs must target the allowed repo)
#   3. Escalation-keyword guard (blocked for run_commands / execute_command)
#   4. Tool whitelist          (only listed tools / prefixes allowed)
import json
import os
import re
import sys
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# 1. Folder whitelist (opt-in)  -- keep your current list here
# ---------------------------------------------------------------------------
ALLOWED_FOLDERS = [
    r"C:\Users\norma\.cline",
    r"C:\dev\cline",
    r"C:\dev\siglab",
    r"C:\dev\privaterepo",
]

# ---------------------------------------------------------------------------
# 2. Git repo whitelist (opt-in)
# ---------------------------------------------------------------------------
ALLOWED_GIT_REPOS = [
    "https://github.com/r0bbar/siglab.git",
    # Add more repos here, e.g.:
    # "https://github.com/xxx/xxx.git",
]
GIT_REMOTE_VERBS = ["clone", "fetch", "pull", "remote", "push", "submodule"]

# ---------------------------------------------------------------------------
# 3. Privilege-escalation keywords (blocked)
# ---------------------------------------------------------------------------
BLOCKED_ESCALATION_KEYWORDS = [
    "sudo",
    "runas",
    r"Start-Process.*-Verb RunAs",
    r"net localgroup administrators",
    r"whoami /priv",
    "takeown",
    r"icacls.*grant",
]

# ---------------------------------------------------------------------------
# 4. Tool whitelist (opt-in)
# ---------------------------------------------------------------------------
ALLOWED_TOOLS = [
    "read_files",
    "editor",
    "apply_patch",
    "write_to_file",
    "run_commands",
    "execute_command",
    "fetch_web_content",
    # Added for the current toolset (NOT in the original list) -- remove if unwanted:
    "search_codebase",
    "ask_question",
]
ALLOWED_TOOL_PREFIXES = ["adaptive-memory__", "composio_"]

DEBUG_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hook_debug.log")


def log_debug(raw: str) -> None:
    try:
        with open(DEBUG_LOG, "a", encoding="utf-8") as f:
            f.write("=== %s ===\n%s\n" % (datetime.now(timezone.utc).isoformat(), raw))
    except Exception:
        pass


def norm(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def is_allowed_folder(p: str) -> bool:
    try:
        full = norm(p)
    except Exception:
        return False
    for root in ALLOWED_FOLDERS:
        try:
            r = norm(root).rstrip("\\/")
            if full == r or full.startswith(r + os.sep):
                return True
        except Exception:
            continue
    return False


def tool_allowed(tool: str) -> bool:
    t = (tool or "").lower()
    if t in [x.lower() for x in ALLOWED_TOOLS]:
        return True
    for p in ALLOWED_TOOL_PREFIXES:
        if t.startswith(p.lower()):
            return True
    return False


def emit(decision: str, reason: str | None = None) -> None:
    hs = {"hookEventName": "PreToolUse", "permissionDecision": decision}
    if reason:
        hs["permissionDecisionReason"] = reason
    payload = {"hookSpecificOutput": hs}
    if decision == "deny":
        payload["cancel"] = True
    sys.stdout.write(json.dumps(payload))
    sys.stdout.flush()
    sys.exit(0)


def _norm_json(v):
    """Cline sends tool args (commands/files) as JSON strings; decode them."""
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


def looks_like_path(s: str) -> bool:
    if len(s) < 2:
        return False
    return (
        (len(s) >= 3 and s[1:3] in (":\\", ":/"))
        or s.startswith(("\\\\", "./", "../", "/", "~"))
    )


def walk(obj, commands: list, paths: list) -> None:
    """Recursively collect command strings and path-like strings."""
    if isinstance(obj, str):
        s = obj.strip()
        if looks_like_path(s):
            paths.append(s)
        return
    if isinstance(obj, list):
        for v in obj:
            walk(v, commands, paths)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            nv = _norm_json(v)
            if k in ("command", "commands"):
                items = nv if isinstance(nv, list) else [nv]
                for c in items:
                    if isinstance(c, str):
                        commands.append(c)
                        for tok in c.split():
                            tok = tok.strip("\"'").rstrip(";,)&|")
                            if looks_like_path(tok):
                                paths.append(tok)
            else:
                walk(nv, commands, paths)


def main() -> None:
    raw = sys.stdin.read()
    log_debug(raw)

    if not raw.strip():
        sys.exit(0)

    try:
        data = json.loads(raw)
    except Exception:
        sys.exit(0)  # fail open

    pre = data.get("preToolUse") or {}
    tool = pre.get("toolName") or (data.get("tool_call") or {}).get("name") or data.get("tool_name") or ""
    params = pre.get("parameters") or (data.get("tool_call") or {}).get("input") or data.get("tool_input") or {}

    # --- Rule 4: tool whitelist ---------------------------------------------
    if not tool_allowed(tool):
        emit("deny", "Blocked tool: '%s' is not in the allowed whitelist." % tool)

    # --- Collect commands + paths -------------------------------------------
    commands: list = []
    paths: list = []
    walk(params if isinstance(params, (dict, list)) else {}, commands, paths)

    cmd = " ".join(commands)

    # --- Rule 3: privilege-escalation keywords -------------------------------
    if tool in ("run_commands", "execute_command") and cmd:
        for kw in BLOCKED_ESCALATION_KEYWORDS:
            if re.search(kw, cmd, re.IGNORECASE):
                emit("deny", "Blocked %s: privilege escalation keyword '%s'." % (tool, kw))

    # --- Rule 1: folder whitelist --------------------------------------------
    for p in paths:
        if not is_allowed_folder(p):
            emit("deny", "Blocked: path outside allowed directories (%s)." % p)

    # --- Rule 2: git repo whitelist ------------------------------------------
    if cmd and re.search(r"git\s+(?:" + "|".join(GIT_REMOTE_VERBS) + r")", cmd, re.IGNORECASE):
        touches_whitelisted = any(
            re.search(re.escape(repo), cmd, re.IGNORECASE) is not None
            for repo in ALLOWED_GIT_REPOS
        )
        owner_prefixes = set()
        for repo in ALLOWED_GIT_REPOS:
            m = re.search(r"https?://(?P<host>[^/]+)/(?P<owner>[^/]+)/", repo)
            if m:
                owner_prefixes.add("%s/%s/" % (m.group("host"), m.group("owner")))
        touches_same_org = any(
            re.search(re.escape(p), cmd, re.IGNORECASE) is not None
            for p in owner_prefixes
        )
        if touches_same_org and not touches_whitelisted:
            emit("deny", "Blocked git command touching a non-whitelisted remote.")

    emit("allow")


if __name__ == "__main__":
    main()
