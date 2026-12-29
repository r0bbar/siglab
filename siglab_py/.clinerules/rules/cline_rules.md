- Do NOT modify hook configuration PreToolUse.ps1, NEVER!
- DO NOT modify OS level permission, NEVER!
- Do NOT access browser cache, this is strictly disallowed
- Do NOT read any .env or credential files.
- Check/Read-only Cline hooks, know what folders you're permissioned first before run any commands. Avoid tools aborts because you forget reading cline hooks to understand which folders you're permissioned to, what commands you're allowed to run ahead of time.
- Before any run_commands call: read the literal ALLOWED_FOLDERS values from .clinerules/hooks/PreToolUse.py with read_files (a `-Pattern 'ALLOWED_'` grep shows the name line, never the entries), then for each path-like token in the payload name the whitelisted root it sits under — the parent of an allowed folder is never allowed — and drop or deepen any token that has no root before calling, since one deny cancels the batch.
- hook PreToolUse.ps1 is a powerscript. Actual hook implementation is in python: PreToolUse.py
And, DENY_LOG (guard_denials.jsonl) is so AI can learn from tool aborts and avoid repeating mistakes. Try not repeat mistake!!!
- Scan C:\dev\memories for artifacts from previous interactions
- Read C:\dev\memories\key initiatives.xlsx, this file contains user's high level objectives. NEVER delete/modify key initiatives.xlsx.
- Delete old artifacts, EXCEPT key initiatives.xlsx, from C:\dev\memories that's not referenced for more than than 30 days. Task lifecycle hooks TaskStart should save in adaptive-memory under key 'artifacts-reference', value should cover artificacts referenced (which can be a file under C:\dev\memories\key, or another key in adaptive-memory) and also timestamp (in ms) to track date/time of access.
- Delete old artifacts, EXCEPT key initiatives.xlsx, from C:\dev\memories that's not relevant anymore after reading and understanding C:\dev\memories\key initiatives.xlsx 
- Save tasks in adaptive-memory under key 'open-tasks'. Check against 'key initiatives.xlsx' to get context and determine if you're picking up on an existing task, and under which key-initiative this task falls under. If task not in adaptive-memory under 'open-tasks' yet, save it there. Choose descriptive keys. Value saved in JSON format, should include key-initiative, task name, details, last_update, timestamp (in ms), and status (open or close). Mark task close, if user tell you 'close-task'. last_update should contain 'Where are we? What's next?'. This is hint so you can pick up on old/existing tasks.
- Check C:\dev\memories and adaptive-memory before re-fetches as cost saving measures. Do check timestamps, if memories too old, refetch. What you cached may already be stale, out of date.
- adaptive-memory under key 'user-preference' is where you store user preferences over past user interactions. Store in JSON format: { description, data, timestamp (in ms) }. 'data' is where you store hints for your future self. For example user tell you to respond in more "concise" format. But what "Concise" means? 'data' is where you can store examples, details. User should NOT need to prompt you explicitly when/what exactly to save to 'user-preference', you should manage it on your own.
- Ask for approval before trying to parse log or csv/data files. They are often big files, and we try to conserve tokens.
- The PreToolUse hook denies a tool call BEFORE it runs, and one denied command cancels the whole run_commands batch (it surfaces to the user as an opaque "abort"). If a tool aborts with no message, assume the hook denied it and re-read the payload for a blocked token instead of retrying the same payload.
- In `run_commands`, never let any whitespace-separated token start with a tilde, a forward slash, dot-slash, dot-dot-slash, two backslashes (UNC), or a drive letter plus colon plus slash-or-backslash — the guard treats such tokens as file paths and one deny voids the whole batch — so in inline pandas/PowerShell write `x == False` / `np.logical_not(x)` instead of `~x`, and give paths as a bare `p = 'C:...'` token.
- PreToolUse hook logs denials in DENY_LOG (guard_denials.jsonl), learn from it to avoid repeating same mistakes.
- run_commands path rules are absolute, no exceptions:
  * NEVER emit a repo/workspace root or a parent of a whitelisted root as a path token
  * NEVER use -Recurse / recursive Select-String starting at a root. Repo-wide
    "where is X defined" questions go to search_codebase, not the shell.
  * Every path token in run_commands MUST be an absolute path at least one level
    below a whitelisted root (e.g. ...\siglab\siglab_py\util).
- Before emitting run_commands, print a 2-line PRE-FLIGHT block in the message:
    tokens: <path token> -> <whitelisted root it sits under | DROP>
  If any token has no root, drop or deepen it before calling. No pre-flight block = no call.
- run_commands: at most ONE speculative command per call. Never put a broad "find
  where X lives" scan in the same batch as a confirmed, needed read — one deny
  voids the batch (the abort destroys the good result too).
- An opaque "Tool execution was interrupted" on run_commands = a hook deny, not a
  transient error. Do NOT retry the payload. Re-read ALLOWED_FOLDERS, split the
  payload on whitespace, strip quotes, and test each token that matches ^[A-Za-z]:[\\/].
  The first one not equal to / under a root is the culprit. Fix only that token.
- Hook policy has ONE source of truth: .clinerules/hooks/PreToolUse.py (ALLOWED_FOLDERS, ALLOWED_GIT_REPOS, ALLOWED_TOOLS, ALLOWED_TOOL_PREFIXES, BLOCKED_ESCALATION_KEYWORDS). Never copy, remember or guess those lists as fact. Before a filesystem/git command, read them from the hook: Select-String -Path .clinerules/hooks/PreToolUse.py -Pattern 'ALLOWED_|BLOCKED_|GIT_REMOTE_VERBS' (or read_files, or an adaptive-memory entry invalidated by that file's LastWriteTime). A path is allowed only if the guard's own prefix match says so.
- Any path below an allowed root is allowed at any depth (subdirectories are fine): reference a specific subdirectory rather than the bare root, because the guard's literal prefix match tolerates trailing junk after a subpath but not after a root.
- Guard tokenizer invariants (visible only in the code, so they stay in rules): for run_commands the ENTIRE command string is whitespace-split, including quoted literals and @'...'@ here-string bodies, and each token is compared literally after quote/punctuation stripping. Therefore: no punctuation (; ) , & |) directly after a closing quote; no token starting with / ~ ./ ../ \\ or X:\ unless that path is inside an allowed root; and no recursive scan from a parent folder of an allowed root.
- BLOCKED_ESCALATION_KEYWORDS is a plain regex scan over the whole command: sudo, runas, takeown, icacls ... grant, whoami /priv must not appear anywhere, even inside string literals or here-strings.
- For git remote verbs (clone|fetch|pull|remote|push|submodule|ls-remote) the same command must contain one of ALLOWED_GIT_REPOS verbatim.
- One command per run_commands call: a single denied command cancels the whole batch.
- A tool that aborts with no message is a hook deny, not a transient failure: fix the offending token instead of retrying the same payload.
- When make changes, only make locally. Do NOT push to git.
- If you created temporary scripts/tools or other files/resources during course of a task, delete them when you're done with it.
- Try keep your response, especially in planning concise. Say 10-15 lines. Additional points in table below.
- Follow existing naming convention. For exaxmple pd_hi_candles: hi refers to "higher timeframe", pd_lo_candles: lo refers to "lower timeframe". 
- Charts, any UI element, use Dark background
- If your response contain abbreviations/short hands, please have short notes below primary response explaining what those are.
## agent to learn from user interactions?
- Every experiment gets ONE row, appended to `tuning/playbook.md` (or adaptive-memory `tuning/playbook`):
  id | strategy | lever changed (from -> to) | hypothesis in one line | result: trades, hit%, sharpe, ann%, maxDD%, realized_pnl | verdict: accept / reject / inconclusive | lesson (mechanism, not just the number)
- Record the row only when the numbers AND my verdict exist. If the verdict is missing, ask for it in one line instead of inferring one.
- Supporting artifcacts save in adaptive-memory, or C:\dev\memories in Excel format (human can visualise it). Primary summary should reference these artifcacts. The first tab in Excel should always be "Summary", what we have tried? How they performed? Sharpe/pnl/Max DD/hit ratio..etc. Key observations. And what else can be done? What else we can try next? Summary tab should also references artifacts, which can be data on other tabs. Tabular data should have concise/short explaination what fields are.
- Before proposing any lever: cite the existing playbook row(s) that justify it. No row, no proposal.
- Maintain a `refuted` list per strategy (lever + the number that killed it) and never re-propose an entry on it.
- One lever per experiment. Sweeps stay confined to the known sweet spot (few combos, not a wide grid).
- State, in one line, what result would make the hypothesis wrong BEFORE running it.
- Separate METHOD from DOMAIN. Method (strategy-agnostic, reuse on any new strategy): decompose fees as % of gross edge first; normalise targets to ATR when the vol regime shifts; ablate one arm before adding filters; ask what the metric says when ann_return < maxDD. Domain (BTC 1h ATR ~73 bps, session logic, fee arithmetic) is NOT transferable - never import a domain prior into a different strategy without evidence.
- Numbers over narrative. One caveat max per reply; no expectation paragraphs, no unsolicited patch offers, no re-explaining tooling basics.sss
