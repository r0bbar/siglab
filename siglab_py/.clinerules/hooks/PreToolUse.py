#!/usr/bin/env python
# PreToolUse.py - LEARN-FROM-ABORTS COPY of the Cline PreToolUse guard.
#
# SOURCE  : C:\dev\sigstrats\.clinerules\hooks\PreToolUse.py  (live hook, READ-ONLY
#           for the agent - rule 6 of that very guard protects it)
# COPIED  : the complete GUARD section - every constant and every deny message is
#           identical to the live file (folder / git-repo / escalation / tool /
#           git-history / protected-path / credential rules). Copied 2026-12-29.
# NOT COPIED: the TASKSTART RECALL and USERPROMPTSUBMIT CAPTURE sections. They
#           only inject recall text and never deny/cancel, so they cannot cause an
#           abort. main() here exits(0) silently on a lifecycle payload instead.
#
# WHAT IS ADDED (the whole point of the copy):
#   1. try/except around main(): an unexpected exception is appended to
#      guard_errors.log AND reported through the normal deny channel, instead of
#      surfacing as an opaque "Tool execution was interrupted" abort.
#   2. every deny goes through one function, deny(), which appends one JSON line
#      to guard_denials.jsonl: {ts, tool, rule, offending, message}
#      -> "which token killed this batch, and which rule fired" in one place.
#   3. --explain [N] replay mode. The live hook already writes EVERY raw payload
#      to hook_debug.log (log_debug runs before any decision), so this copy can
#      re-run the rules offline over the last N logged payloads and print the
#      culprit token(s). No edit to the live hook is needed for that.
#
# USAGE:
#   python PreToolUse.py --explain       # last 3 tool payloads
#   python PreToolUse.py --explain 1     # the most recent one
#   python PreToolUse.py --explain 0     # every logged payload
#   python PreToolUse.py --denies 10     # last 10 payloads the guard DENIES
#   python PreToolUse.py --dump 1        # raw payloads, newest last
#   (no arg: normal hook mode - raw payload JSON on stdin, decision JSON on stdout)
#
# NOTE: this file is NOT wired into Cline (only the .ps1 wrappers in the hooks
# folder are). It is a workbench copy. To get the same denial log from the LIVE
# hook, the user can port the block marked "PORT ME" into PreToolUse.py himself.
import json
import os
import re
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
DENY_LOG = os.path.join(HERE, "guard_denials.jsonl")
ERROR_LOG = os.path.join(HERE, "guard_errors.log")
# the live hook's own debug log (it holds every raw payload it was handed)
LIVE_HOOK_LOG = os.path.join(
    r"C:\dev\sigstrats\.clinerules\hooks", "hook_debug.log")


# ---------------------------------------------------------------------------
# 1. Folder whitelist (opt-in)  -- keep your current list here
# ---------------------------------------------------------------------------
ALLOWED_FOLDERS = [
    r"C:\dev\memories",
    r"C:\Users\xxx\.cline\hooks",   # hooks only - NOT the whole .cline (secrets.json/providers.json live there)
    r"C:\dev\siglab\siglab_py\.clinerules\hooks",
    r"C:\dev\some_private_repo\.clinerules\hooks",
    r"C:\dev\siglab",
    r"C:\dev\some_private_repo\backtests",
    r"C:\dev\some_private_repo\analysis",
    r"C:\dev\some_private_repo\trading",
    r"C:\dev\some_private_repo\market_data_providers",
    r"C:\dev\some_private_repo\ai\prompts",
]

# ---------------------------------------------------------------------------
# 2. Git repo whitelist (opt-in)
# ---------------------------------------------------------------------------
ALLOWED_GIT_REPOS = [
    "https://github.com/r0bbar/siglab.git",
    "https://github.com/r0bbar/some_private_repo.git",
]
GIT_REMOTE_VERBS = ["clone", "fetch", "pull", "remote", "push", "submodule", "ls-remote"]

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
    "pdf-reader__pdf_info",
    "pdf-reader__pdf_read_all",
    "pdf-reader__pdf_read_pages"
]

PATH_TOOLS = {"read_files", "editor", "apply_patch", "write_to_file",
              "run_commands", "execute_command",
              "pdf-reader__pdf_info", "pdf-reader__pdf_read_all", "pdf-reader__pdf_read_pages"}

ALLOWED_TOOL_PREFIXES = ["adaptive-memory__", "composio_"]

# ---------------------------------------------------------------------------
# 5. Git history guard (blocked)
#    Blocks commands that read or rewrite git history.
#    Note: "git status", "git add", "git commit", "git branch" (listing) are
#    NOT blocked by default (commit is how you save work).
# ---------------------------------------------------------------------------
BLOCKED_GIT_HISTORY_VERBS = [
    "log",
    "show",
    "reflog",
    "rev-list",
    "rev-parse",   # reveals commit hashes / history refs
    "blame",
    "cat-file",
    "diff-tree",
    "diff-index",
    "whatchanged",
    "shortlog",
    "describe",
    "name-rev",
    "cherry",
    "fsck",
    "verify-commit",
    "verify-tag",
    "bisect",
    "stash",       # stash list/show reveals history-like snapshots
    "reset",       # rewriting history
    "rebase",      # rewriting history
    "filter-branch",
    "filter-repo",
    "replace",
    "gc",          # can prune/unreachable history
    "prune",
]

# Also block raw reads of the .git directory / history files
BLOCKED_GIT_PATHS = [
    r"\.git[\\/](?:logs|objects|refs|COMMIT_EDITMSG|ORIG_HEAD|FETCH_HEAD|MERGE_HEAD|CHERRY_PICK_HEAD)",
    r"\.git[\\/]HEAD",
    r"\.git[\\/]index",
]

# ---------------------------------------------------------------------------
# 6. Hardening (security review 2026-12-18)
#    - PROTECTED_WRITE_PATHS : hook/rule files are read-only for the agent
#    - DENIED_PATH_PATTERNS  : secrets never readable, even under allowed roots
# ---------------------------------------------------------------------------
PROTECTED_WRITE_PATHS = [
    r"C:\dev\sigstrats\.clinerules",
    r"C:\dev\siglab\siglab_py\.clinerules",
    r"C:\Users\norma\.cline\hooks",
]
WRITE_TOOLS = ("editor", "apply_patch", "write_to_file")
DENIED_PATH_PATTERNS = [
    r"\\secrets\.json$",
    r"\\providers\.json$",
    r"\\globalState\.json$",
    r"\\\.env(\.|$)",
    r"\\id_rsa(\.|$)",
    r"\.pem$",
]
# extra escalation keywords (best effort; quoting/whitespace tricks are
# flattened before matching, see _escalation_hit)
BLOCKED_ESCALATION_KEYWORDS_EXTRA = [
    r"add-localgroupmember",
    r"new-localuser",
    r"set-executionpolicy",
    r"reg\s+add\b.*\\run\b",
    r"schtasks\b.*\/create",
    r"invoke-expression",
    r"\biex\b",
    r"start-bitstransfer",
    r"-verb\s+runas",
]
# git global options that may sit between "git" and the subcommand
GIT_GLOBAL_OPTS = r"(?:-C\s+\S+\s+|-c\s+\S+\s+|--?[A-Za-z][A-Za-z0-9-]*(?:=\S+)?\s+)*"
_URL_RE = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)
_META_RE = re.compile(r"[\[\]()*|?^$+{}<>]")
_DATE_RE = re.compile(r"^\d{1,4}[/\-.]\d{1,2}[/\-.]\d{1,4}$")


def _under_any(p: str, roots) -> bool:
    try:
        full = norm(p)
    except Exception:
        return False
    for root in roots:
        try:
            r = norm(root).rstrip("\\/")
            if full == r or full.startswith(r + os.sep):
                return True
        except Exception:
            continue
    return False


def _denied_path(p: str) -> bool:
    for pat in DENIED_PATH_PATTERNS:
        if re.search(pat, p, re.IGNORECASE):
            return True
    return False


def _flat(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").replace('"', "").replace("'", ""))


def _escalation_hit(cmd: str):
    flat = _flat(cmd)
    for kw in BLOCKED_ESCALATION_KEYWORDS + BLOCKED_ESCALATION_KEYWORDS_EXTRA:
        if re.search(kw, cmd, re.IGNORECASE) or re.search(kw, flat, re.IGNORECASE):
            return kw
    return None


def _git_remote_allowed(cmd: str) -> bool:
    toks = [t.strip("\"'") for t in cmd.split()]
    return any(tok == repo for repo in ALLOWED_GIT_REPOS for tok in toks)


DEBUG_LOG = os.path.join(HERE, "hook_debug.log")


def log_debug(raw: str) -> None:
    try:
        if os.path.exists(DEBUG_LOG) and os.path.getsize(DEBUG_LOG) > 2 * 1024 * 1024:
            try:
                os.replace(DEBUG_LOG, DEBUG_LOG + ".old")
            except Exception:
                pass
        with open(DEBUG_LOG, "a", encoding="utf-8") as f:
            f.write("=== %s ===\n%s\n" % (datetime.now(timezone.utc).isoformat(), raw))
    except Exception:
        pass


# =============================== PORT ME ===================================
# (added to the copy 2026-12-29) every denial is recorded, never lost.
def _append_line(path: str, obj) -> None:
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception:
        pass


def record_denial(tool: str, rule: str, offending: str, message: str) -> None:
    _append_line(DENY_LOG, {
        "ts": datetime.now(timezone.utc).isoformat(),
        "tool": tool,
        "rule": rule,
        "offending": (offending or "")[:400],
        "message": message,
    })


def record_error(where: str, exc) -> None:
    _append_line(ERROR_LOG, {
        "ts": datetime.now(timezone.utc).isoformat(),
        "where": where,
        "error": repr(exc),
    })
# ============================= END PORT ME =================================


def norm(p: str) -> str:
    return os.path.normcase(os.path.realpath(os.path.abspath(p)))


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


_CURRENT_TOOL = [""]      # set by run_guard so deny() can label the record


def deny(rule: str, message: str, offending: str = "") -> None:
    """Single exit point for DENY (added to the copy): record, then emit."""
    record_denial(_CURRENT_TOOL[0], rule, str(offending), message)
    emit("deny", message)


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
    if _URL_RE.match(s) or _DATE_RE.match(s):
        return False
    if len(s) >= 3 and s[1:3] in (":\\", ":/"):
        return True
    if s.startswith(("\\\\", "./", "../", "/", "~", ".\\", "..\\")):
        return True
    if _META_RE.search(s):        # cmdlet flags / regex-ish tokens are not paths
        return False
    if ".." in s and ("/" in s or "\\" in s):
        return True
    return "\\" in s or "/" in s   # relative path (was a whitelist-bypass hole)


def looks_like_path_token(tok: str) -> bool:
    if looks_like_path(tok):
        return True
    if _URL_RE.match(tok) or _DATE_RE.match(tok) or _META_RE.search(tok):
        return False
    return "\\" in tok or "/" in tok


def walk(obj, commands: list, paths: list) -> None:
    """Recursively collect command strings and path-like strings."""
    if isinstance(obj, str):
        s = obj.strip()
        if looks_like_path_token(s):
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
                            if looks_like_path_token(tok):
                                paths.append(tok)
            else:
                walk(nv, commands, paths)


# ===========================================================================
# THE GUARD  (verbatim rule logic from the live PreToolUse.py main())
#   deny_fn is the only change: live mode = deny() (record + emit + exit),
#   --explain mode = a collector, so one payload can report ALL its findings.
# ===========================================================================
def run_guard(data, deny_fn=None) -> None:
    if deny_fn is None:
        deny_fn = deny
    pre = data.get("preToolUse") or {}
    tool = pre.get("toolName") or (data.get("tool_call") or {}).get("name") or data.get("tool_name") or ""
    params = pre.get("parameters") or (data.get("tool_call") or {}).get("input") or data.get("tool_input") or {}
    _CURRENT_TOOL[0] = tool

    # --- Rule 4: tool whitelist ---------------------------------------------
    if not tool_allowed(tool):
        deny_fn("tool_whitelist",
                "Blocked tool: '%s' is not in the allowed whitelist." % tool, tool)

    # --- Collect commands + paths (only for tools that take paths) ----------
    commands: list = []
    paths: list = []
    if str(tool).lower() in PATH_TOOLS:
        walk(params if isinstance(params, (dict, list)) else {}, commands, paths)

    cmd = " ".join(commands)

    # --- Rule 3: privilege-escalation keywords -------------------------------
    if tool in ("run_commands", "execute_command") and cmd:
        kw = _escalation_hit(cmd)
        if kw:
            deny_fn("escalation_keyword",
                    "Blocked %s: privilege escalation keyword '%s'." % (tool, kw), kw)

    # --- Rule 1: folder whitelist --------------------------------------------
    for p in paths:
        if not is_allowed_folder(p):
            deny_fn("folder_whitelist",
                    "Blocked: path outside allowed directories (%s)." % p, p)

    # --- Rule 2: git repo whitelist ------------------------------------------
    if cmd and re.search(
        r"\bgit\s+" + GIT_GLOBAL_OPTS + r"(?:" + "|".join(GIT_REMOTE_VERBS) + r")\b",
        cmd, re.IGNORECASE,
    ):
        if not _git_remote_allowed(cmd):
            deny_fn("git_remote", "Blocked git command touching a non-whitelisted remote.", cmd)

    # --- Rule 5: git history guard -------------------------------------------
    if cmd:
        # 5a. Block git history/inspection/rewrite subcommands
        hist_re = r"\bgit\s+" + GIT_GLOBAL_OPTS + r"(?:" + "|".join(BLOCKED_GIT_HISTORY_VERBS) + r")\b"
        m = re.search(hist_re, cmd, re.IGNORECASE)
        if m:
            deny_fn("git_history",
                    "Blocked git history command: '%s'." % m.group(0).strip(), m.group(0).strip())
        if re.search(r"\bgit\b[^\n]*-c\s+alias\.", cmd, re.IGNORECASE):
            deny_fn("git_alias", "Blocked git alias definition inside a command.", cmd)

        # 5b. Block git diff against commits/refs (allow working-tree diff only)
        diff_m = re.search(r"\bgit\s+(?:-[^\s]+\s+)*diff\b(.*)$", cmd, re.IGNORECASE)
        if diff_m:
            args = diff_m.group(1)
            if re.search(r"(\bHEAD\b|[0-9a-f]{7,40}|~|\^|@\{|\b[A-Za-z0-9_\-./]+\.\.)", args):
                deny_fn("git_diff_history",
                        "Blocked git diff against history/commits.", args.strip())

        # 5c. Block direct reads of .git internals / history files
        for pat in BLOCKED_GIT_PATHS:
            if re.search(pat, cmd, re.IGNORECASE):
                deny_fn("git_path", "Blocked direct read of git history internals.", cmd)

    # Also apply 5c to collected path arguments (file tools)
    for p in paths:
        for pat in BLOCKED_GIT_PATHS:
            if re.search(pat, p, re.IGNORECASE):
                deny_fn("git_path", "Blocked access to git history path (%s)." % p, p)

    # --- Rule 6: hook/rule files are read-only for the agent -----------------
    protected_hit = None
    for p in paths:
        if _under_any(p, PROTECTED_WRITE_PATHS):
            protected_hit = p
            break
    if protected_hit:
        if str(tool).lower() in WRITE_TOOLS:
            deny_fn("protected_path",
                    "Blocked: protected hook/rule path is not writable by the "
                    "agent (%s)." % protected_hit, protected_hit)
        if tool in ("run_commands", "execute_command"):
            deny_fn("protected_path",
                    "Blocked: command references a protected hook/rule path (%s)."
                    % protected_hit, protected_hit)

    # --- Rule 7: credential/secret files are never readable ------------------
    for p in paths:
        if _denied_path(p):
            deny_fn("credential_path", "Blocked: credential/secret file (%s)." % p, p)


def main() -> None:
    raw = sys.stdin.read()
    log_debug(raw)

    if not raw.strip():
        sys.exit(0)

    try:
        data = json.loads(raw)
    except Exception:
        deny("unparseable_payload",
             "Blocked: unparseable hook payload (fail-closed).", raw[:200])

    # Lifecycle payloads (TaskStart / UserPromptSubmit) are NOT tool calls. The
    # live hook handles them in the two sections this copy omits; neither ever
    # denies nor cancels, so here they simply pass through.
    if isinstance(data, dict) and "preToolUse" not in data and (
        isinstance(data.get("taskStart"), dict) or isinstance(data.get("userPromptSubmit"), dict)
    ):
        sys.exit(0)

    run_guard(data)
    emit("allow")


def guarded_main() -> None:
    """ADDED: an internal error must be VISIBLE, never an opaque abort."""
    try:
        main()
    except SystemExit:
        raise
    except BaseException as exc:
        record_error("main", exc)
        deny("guard_internal_error",
             "Blocked: guard raised %s: %s (logged to guard_errors.log)."
             % (type(exc).__name__, exc), "")


# ------------------------------ --explain / --dump --------------------------
def _log_blocks(path: str):
    """Parse hook_debug.log -> ([(stamp, payload_dict), ...], error_text)."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    except Exception as exc:
        return [], "cannot read hook log: %r" % (exc,)
    blocks, cur = [], None
    for line in text.splitlines():
        if line.startswith("=== ") and line.rstrip().endswith(" ==="):
            if cur is not None:
                blocks.append(cur)
            cur = {"stamp": line.strip("= ").strip(), "lines": []}
        elif cur is not None:
            cur["lines"].append(line)
    if cur is not None:
        blocks.append(cur)
    out = []
    for b in blocks:
        raw = "\n".join(b["lines"]).strip()
        try:
            data = json.loads(raw)
        except Exception:
            continue
        if isinstance(data, dict):
            out.append((b["stamp"], data))
    return out, ""


def _payload_summary(data) -> str:
    pre = data.get("preToolUse") or {}
    tool = pre.get("toolName") or (data.get("tool_call") or {}).get("name") or data.get("tool_name") or ""
    params = pre.get("parameters") or (data.get("tool_call") or {}).get("input") or data.get("tool_input") or {}
    lines = ["tool: %s  (whitelisted=%s)" % (tool, tool_allowed(tool))]
    commands, paths = [], []
    if str(tool).lower() in PATH_TOOLS:
        walk(params if isinstance(params, (dict, list)) else {}, commands, paths)
    for p in paths:
        flag = "ok  " if is_allowed_folder(p) else "DENY"
        lines.append("  token %-4s %s" % (flag, p.replace("\n", " ")[:220]))
    for c in commands:
        lines.append("  command      %s" % c.replace("\n", " ")[:220])
    findings = []

    def _collect(rule, message, offending=""):
        findings.append((rule, message, str(offending)))

    run_guard(data, _collect)
    if findings:
        lines.append("VERDICT: DENY -> this is the abort you saw")
        for rule, message, offending in findings:
            lines.append("  rule=%-18s offending=%s" % (rule, offending.replace("\n", " ")[:220]))
            lines.append("    %s" % message.replace("\n", " ")[:220])
    else:
        lines.append("VERDICT: ALLOW")
    return "\n".join(lines)


def cmd_explain(n: int) -> int:
    src = LIVE_HOOK_LOG if os.path.isfile(LIVE_HOOK_LOG) else DEBUG_LOG
    blocks, err = _log_blocks(src)
    if err:
        print(err)
    payloads = [(s, d) for s, d in blocks
                if "preToolUse" in d or "tool_call" in d or "tool_name" in d]
    print("explain: source %s ; %d tool payload(s) in %d logged block(s)"
          % (src, len(payloads), len(blocks)))
    if not payloads:
        return 0
    picked = payloads[-n:] if n > 0 else payloads
    for stamp, data in picked:
        print("")
        print("--- %s ---" % stamp)
        print(_payload_summary(data))
    return 0


def cmd_denies(n: int) -> int:
    """Only the logged payloads the guard would DENY - i.e. the aborts."""
    src = LIVE_HOOK_LOG if os.path.isfile(LIVE_HOOK_LOG) else DEBUG_LOG
    blocks, err = _log_blocks(src)
    if err:
        print(err)
    payloads = [(s, d) for s, d in blocks
                if "preToolUse" in d or "tool_call" in d or "tool_name" in d]
    bad = []
    for stamp, data in payloads:
        summary = _payload_summary(data)
        if "VERDICT: DENY" in summary:
            bad.append((stamp, summary))
    print("denies: %d of %d logged payload(s) would be DENIED" % (len(bad), len(payloads)))
    for stamp, summary in (bad[-n:] if n > 0 else bad):
        print("")
        print("--- %s ---" % stamp)
        print(summary)
    return 0


def cmd_dump(n: int) -> int:
    src = LIVE_HOOK_LOG if os.path.isfile(LIVE_HOOK_LOG) else DEBUG_LOG
    blocks, err = _log_blocks(src)
    if err:
        print(err)
    picked = blocks[-n:] if n > 0 else blocks
    print("dump: source %s ; %d block(s)" % (src, len(blocks)))
    for stamp, data in picked:
        print("--- %s ---" % stamp)
        print(json.dumps(data, ensure_ascii=False)[:2000])
    return 0


if __name__ == "__main__":
    _argv = sys.argv[1:]
    if _argv and _argv[0] in ("--explain", "-e"):
        _n = 3
        if len(_argv) > 1:
            try:
                _n = int(_argv[1])
            except Exception:
                _n = 3
        sys.exit(cmd_explain(_n))
    if _argv and _argv[0] in ("--denies", "-d"):
        _n = 10
        if len(_argv) > 1:
            try:
                _n = int(_argv[1])
            except Exception:
                _n = 10
        sys.exit(cmd_denies(_n))
    if _argv and _argv[0] == "--dump":
        _n = 1
        if len(_argv) > 1:
            try:
                _n = int(_argv[1])
            except Exception:
                _n = 1
        sys.exit(cmd_dump(_n))
    guarded_main()




