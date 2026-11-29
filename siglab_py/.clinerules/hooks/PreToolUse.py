# PreToolUse.py - Cline security guard: enforce folder whitelist only.
import json
import os
import sys
from datetime import datetime, timezone

ALLOWED_FOLDERS = [
    r"C:\Users\norma\.cline",
    r"C:\dev\cline",
    r"C:\dev\siglab",
    r"C:\dev\privaterepo",
]

# Set to None once it's confirmed working, to stop logging.
DEBUG_LOG = r"C:\dev\siglab\siglab_py\.clinerules\hooks\hook_debug.log"


def log_debug(raw: str) -> None:
    if not DEBUG_LOG:
        return
    try:
        with open(DEBUG_LOG, "a", encoding="utf-8") as f:
            f.write("=== %s ===\n%s\n" % (datetime.now(timezone.utc).isoformat(), raw))
    except Exception:
        pass


def norm(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def is_allowed(p: str) -> bool:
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


def looks_like_path(s: str) -> bool:
    if len(s) < 2:
        return False
    return (
        (len(s) >= 3 and s[1:3] in (":\\", ":/"))
        or s.startswith(("\\\\", "./", "../", "/", "~"))
    )


def collect_paths(obj, acc: list) -> None:
    """Recursively find every path-like string anywhere in the payload."""
    if isinstance(obj, str):
        if looks_like_path(obj.strip()):
            acc.append(obj.strip())
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("command", "commands"):
                items = v if isinstance(v, list) else [v]
                for c in items:
                    if isinstance(c, str):
                        for tok in c.split():
                            tok = tok.strip("\"'").rstrip(";,)&|")
                            if looks_like_path(tok):
                                acc.append(tok)
            else:
                collect_paths(v, acc)
        return
    if isinstance(obj, list):
        for v in obj:
            collect_paths(v, acc)


def main() -> None:
    raw = sys.stdin.read()
    log_debug(raw)

    if not raw.strip():
        sys.exit(0)  # nothing to check -> allow

    try:
        data = json.loads(raw)
    except Exception:
        sys.exit(0)  # unparseable -> allow (fail open)

    paths: list = []
    collect_paths(data, paths)

    for p in paths:
        if not is_allowed(p):
            emit("deny", "Blocked: path outside allowed directories (%s)" % p)

    emit("allow")


if __name__ == "__main__":
    main()