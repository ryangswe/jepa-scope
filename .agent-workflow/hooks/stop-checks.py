#!/usr/bin/env python3
"""Stop checks: hold a session that broke a check which passed earlier in the same session.

Installed by the workflow kit (managed: `workflow-kit sync` updates it). It does nothing until the
repository lists checks under "stop_checks" in .agent-workflow/config.json:

    "stop_checks": [
      {"name": "tests", "command": "python3 -m unittest", "timeout_seconds": 60}
    ]

`workflow-kit` wires it twice in .claude/settings.json:

- `stop-checks.py baseline`, a PreToolUse hook on Edit|Write|NotebookEdit. On the session's first
  edit to a file in this checkout it runs the checks before the edit lands and records which pass.
  It never blocks the edit.
- `stop-checks.py stop`, a Stop hook. When the checkout has changed since the last run it runs the
  same checks again. A check that passed earlier in the session and now fails holds the session
  once (exit 2, with the check's command, exit status and last lines on stderr). It can't hold again
  until it has passed once more, and no check holds while `stop_hook_active` is set, so the hook
  can't loop. A check that was already failing, or has never passed in this session, only produces
  a notice.

Antigravity (`stop-checks.py baseline|stop --format antigravity`, wired in .agents/hooks.json): the
same commands on Antigravity's payload (`conversationId`, `continuationActive`). A hold answers
{"decision": "continue", "reason": <the check's record>} on stdout; anything else answers
{"decision": "allow"}. Notices go to stderr, and the hook always exits 0.

The checks must be a fixed set, write no file git can see, and be safe to run twice at once. Any
unexpected failure exits 0: a broken hook must mean "no hook", never "no stopping" or "no edits".
POSIX only: on a platform without os.killpg it does nothing. Standard library, Python 3.9+.
"""

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time

CAP_SECONDS = 120         # all checks together, per run
PER_CHECK_SECONDS = 60    # any one check
DEADLINE_SECONDS = 170    # the whole hook run; the wired hook timeout is 180
GIT_TIMEOUT = 10
KILL_WAIT = 5
STALE_SECONDS = 12 * 3600  # older state is not trusted: a fresh baseline at the next edit
PRUNE_SECONDS = 7 * 86400
LOCK_STALE_SECONDS = 300
LOCK_BIRTH_SECONDS = 10   # an empty lock this young is still being written by its owner
RESERVE_SECONDS = 20      # kept back from the deadline for the fingerprints and the kill wait
PASS_LINES, FAIL_LINES = 5, 20

# A check's state, as section 1 of the kit hooks plan defines it.
UNKNOWN, GREEN, REPORTED, FAILING_FROM_START = "unknown", "green", "reported", "failing_from_start"

CHECKOUT = os.path.realpath(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


# --- small helpers -----------------------------------------------------------------------------

def _git(*args, check=True):
    """Run git in the checkout without taking optional locks; return stdout bytes."""
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", CHECKOUT, *args],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=GIT_TIMEOUT)
    if check and result.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed")
    return result.stdout


def _home_to_tilde(text):
    home = os.path.expanduser("~")
    return text.replace(home, "~") if home and home != "~" else text


# The kit's config is moving from .claude/workflow.json to .agent-workflow/config.json; the new path
# is read first. Until every repository has moved, the old one is read when the new one is absent.
CONFIG_PATHS = (os.path.join(".agent-workflow", "config.json"), os.path.join(".claude", "workflow.json"))


def load_checks():
    """The configured checks, or None when there are none or the config is unusable."""
    raw = None
    for rel in CONFIG_PATHS:  # a config that can't be read is skipped, so a broken new one never
        try:                  # hides a good old one
            with open(os.path.join(CHECKOUT, rel), encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:
            continue
        if isinstance(cfg, dict):
            raw = cfg.get("stop_checks")
            break
    if not isinstance(raw, list) or not raw:
        return None
    checks = []
    for item in raw:
        if not isinstance(item, dict):
            return None
        name, command = item.get("name"), item.get("command")
        timeout = item.get("timeout_seconds", 60)
        if not (isinstance(name, str) and name and isinstance(command, str) and command.strip()):
            return None
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            return None
        checks.append({"name": name, "command": command, "timeout_seconds": float(timeout)})
    return checks


def fingerprint():
    """A hash of the checkout's state: HEAD, status, the full diff and the untracked files' stats."""
    h = hashlib.sha256()
    head = _git("rev-parse", "--verify", "-q", "HEAD", check=False).strip()
    h.update(b"head\0" + head + b"\0")
    status = _git("status", "--porcelain=v1", "-z", "--untracked-files=all")
    h.update(b"status\0" + status + b"\0")
    diff_args = ["diff", "--no-ext-diff", "--no-textconv", "--no-color", "--binary"]
    h.update(b"diff\0" + _git(*diff_args, "HEAD" if head else "--cached") + b"\0")
    for entry in status.split(b"\0"):
        if entry.startswith(b"?? "):
            rel = entry[3:]
            try:
                st = os.lstat(os.path.join(CHECKOUT.encode(), rel))
                h.update(b"untracked\0%s\0%d\0%d\0" % (rel, st.st_size, st.st_mtime_ns))
            except OSError:
                h.update(b"untracked-gone\0" + rel + b"\0")
    return h.hexdigest()


def safe_fingerprint():
    """The fingerprint, or None when git fails or is too slow. None matches nothing, so the checkout
    then counts as changed, as section 1 of the plan says."""
    try:
        return fingerprint()
    except Exception:
        return None


def state_dir():
    rel = _git("rev-parse", "--git-path", "claude-stop-checks").decode().strip()
    path = rel if os.path.isabs(rel) else os.path.join(CHECKOUT, rel)
    os.makedirs(path, exist_ok=True)
    return path


def _session_key(data):
    sid = str(data.get("session_id") or "")
    return re.sub(r"[^A-Za-z0-9_.-]", "_", sid)[:128] or None


def read_state(path):
    try:
        with open(path, encoding="utf-8") as f:
            state = json.load(f)
        return state if isinstance(state, dict) else None
    except Exception:
        return None


def write_state(path, state):
    state["updated"] = time.time()
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def try_lock(path):
    """Take the session's lock file. A lock whose process is gone, or that is too old, is taken over."""
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                with open(path) as f:
                    text = f.read().strip()
                age = time.time() - os.stat(path).st_mtime
            except FileNotFoundError:
                continue  # released meanwhile: try again
            except OSError:
                return False
            pid = int(text) if text.isdigit() else 0
            if not pid and age < LOCK_BIRTH_SECONDS:
                return False  # created but not yet written: its owner is alive
            if pid and _pid_alive(pid) and age < LOCK_STALE_SECONDS:
                return False
            try:
                os.unlink(path)
            except OSError:
                return False
    return False


def release_lock(path):
    try:
        with open(path) as f:
            if f.read().strip() == str(os.getpid()):
                os.unlink(path)
    except OSError:
        pass


def prune(directory):
    now = time.time()
    for name in os.listdir(directory):
        p = os.path.join(directory, name)
        try:
            if now - os.stat(p).st_mtime > PRUNE_SECONDS:
                os.unlink(p)
        except OSError:
            pass


# --- running checks ----------------------------------------------------------------------------

def _kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    try:
        proc.wait(timeout=KILL_WAIT)
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _tail(path, n):
    with open(path, "rb") as f:
        f.seek(0, os.SEEK_END)
        f.seek(max(0, f.tell() - 65536))
        text = f.read().decode("utf-8", "replace")
    lines = [line.rstrip() for line in text.splitlines()]
    while lines and not lines[-1]:
        lines.pop()
    return [_home_to_tilde(line) for line in lines[-n:]]


def run_check(check, timeout):
    """Run one check in its own process group; output goes to a file, never a pipe."""
    with tempfile.NamedTemporaryFile(prefix="stop-check-", suffix=".log", delete=False) as out:
        out_path = out.name
    try:
        with open(out_path, "wb") as out:
            proc = subprocess.Popen(check["command"], shell=True, cwd=CHECKOUT,
                                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                    start_new_session=True)
            timed_out = False
            try:
                code = proc.wait(timeout=max(timeout, 0.1))
            except subprocess.TimeoutExpired:
                timed_out, code = True, None
            _kill_group(proc)  # also ends anything the check left running in the background
        lines = _tail(out_path, PASS_LINES if code == 0 else FAIL_LINES)
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass
    status = f"timed out after {timeout:g}s" if timed_out else f"exit {code}"
    record = "\n".join([f"$ {_home_to_tilde(check['command'])}", status, *lines])
    return {"passed": code == 0 and not timed_out, "timed_out": timed_out, "record": record}


def budgets(checks, available):
    """Per-check timeouts: each at most PER_CHECK_SECONDS, then scaled down so that together they fit
    the cap and the time left. The flag says whether any configured timeout was cut."""
    clamped = [min(c["timeout_seconds"], PER_CHECK_SECONDS) for c in checks]
    limit = max(0.0, min(CAP_SECONDS, available))
    total = sum(clamped)
    scale = min(1.0, limit / total) if total else 1.0
    cut = scale < 1.0 or any(c["timeout_seconds"] > PER_CHECK_SECONDS for c in checks)
    return [t * scale for t in clamped], cut


def time_left(started):
    return DEADLINE_SECONDS - (time.time() - started) - RESERVE_SECONDS


ANTIGRAVITY = False  # set by `--format antigravity`; see _antigravity() below


def _notice(lines):
    if lines:
        if ANTIGRAVITY:  # its stdout carries the decision alone
            print("Stop checks: " + " ".join(lines), file=sys.stderr)
        else:
            print(json.dumps({"systemMessage": "Stop checks: " + " ".join(lines)}))


# --- the two commands --------------------------------------------------------------------------

def _inside_checkout(file_path):
    if not file_path:
        return False
    real = os.path.realpath(file_path)
    if not real.startswith(CHECKOUT + os.sep):
        return False
    directory = os.path.dirname(real)
    while directory != CHECKOUT and not os.path.isdir(directory):
        directory = os.path.dirname(directory)
    top = subprocess.run(["git", "-C", directory, "rev-parse", "--show-toplevel"],
                         stdin=subprocess.DEVNULL, capture_output=True, text=True,
                         timeout=GIT_TIMEOUT).stdout.strip()
    # A worktree under .claude/worktrees/ sits inside this folder but is another checkout.
    return bool(top) and os.path.realpath(top) == CHECKOUT


def cmd_baseline(data, started):
    tool_input = data.get("tool_input") or {}
    if not _inside_checkout(tool_input.get("file_path") or tool_input.get("notebook_path")):
        return 0
    checks, key = load_checks(), _session_key(data)
    if not checks or not key:
        return 0
    directory = state_dir()
    state_path = os.path.join(directory, key + ".json")
    lock_path = os.path.join(directory, key + ".lock")

    def fresh():
        state = read_state(state_path)
        return state is not None and time.time() - state.get("updated", 0) < STALE_SECONDS

    if fresh():
        return 0
    # Parallel edits: wait for the first edit's baseline rather than let this edit land mid-run.
    while not try_lock(lock_path):
        if time.time() - started > DEADLINE_SECONDS - 5:
            return 0
        time.sleep(0.2)
    try:
        if fresh():
            return 0
        prune(directory)
        timeouts, scaled = budgets(checks, time_left(started))
        results, failing = {}, []
        for check, timeout in zip(checks, timeouts):
            timeout = min(timeout, time_left(started))
            if timeout < 1:
                results[check["command"]] = UNKNOWN
                continue
            outcome = run_check(check, timeout)
            if outcome["passed"]:
                results[check["command"]] = GREEN
            elif outcome["timed_out"]:
                results[check["command"]] = UNKNOWN
            else:
                results[check["command"]] = FAILING_FROM_START
                failing.append(check["name"])
        write_state(state_path, {"version": 1, "checks": checks, "results": results,
                                 "fingerprint": safe_fingerprint()})
        notes = []
        if failing:
            notes.append(f"{', '.join(failing)} already failing when this session started to edit; "
                         "they won't hold the session.")
        if scaled:
            notes.append("The configured timeouts were cut to fit the time cap.")
        _notice(notes)
        return 0
    finally:
        release_lock(lock_path)


def cmd_stop(data, started):
    background = data.get("background_tasks")
    checks_now, key = load_checks(), _session_key(data)
    if not checks_now or not key:
        return 0
    if background:
        _notice(["skipped, because background tasks are still running."])
        return 0
    directory = state_dir()
    state_path = os.path.join(directory, key + ".json")
    state = read_state(state_path)
    if state is None:
        return 0  # no file-tool edit in this checkout this session, so nothing to compare with
    lock_path = os.path.join(directory, key + ".lock")
    if not try_lock(lock_path):
        return 0
    try:
        notes = []
        results = dict(state.get("results") or {})
        if time.time() - state.get("updated", 0) >= STALE_SECONDS:
            results = {cmd: UNKNOWN for cmd in results}
        before = safe_fingerprint()
        if before is not None and before == state.get("fingerprint"):
            return 0
        checks = state.get("checks") or []
        if [c["command"] for c in checks] != [c["command"] for c in checks_now]:
            notes.append("stop_checks changed during this session; the commands from its start ran, "
                         "and the new ones run from the next session.")
        timeouts, scaled = budgets(checks, time_left(started))
        if scaled:
            notes.append("The configured timeouts were cut to fit the time cap.")
        active = bool(data.get("stop_hook_active"))
        holds, mark = [], before
        for check, timeout in zip(checks, timeouts):
            command, previous = check["command"], results.get(check["command"], UNKNOWN)
            timeout = min(timeout, time_left(started))
            if timeout < 1:
                notes.append(f"{check['name']} skipped: the run was out of time.")
                continue
            outcome = run_check(check, timeout)
            after = safe_fingerprint()
            if after is not None and mark is not None and after != mark:
                notes.append(f"{check['name']} changed files git can see; ignore them in .gitignore "
                             "so the checks can tell your changes from theirs.")
            mark = after
            if outcome["timed_out"]:
                notes.append(f"{check['name']} timed out.")
            elif outcome["passed"]:
                results[command] = GREEN
            elif previous == GREEN and not active:
                results[command] = REPORTED
                holds.append(outcome["record"])
            elif previous == GREEN:
                notes.append(f"{check['name']} fails after passing earlier; it can hold a later turn.")
            elif previous == REPORTED:
                notes.append(f"{check['name']} still fails; it held the session once already.")
            elif previous == UNKNOWN:
                notes.append(f"{check['name']} fails ({outcome['record'].splitlines()[1]}); it hasn't "
                             "passed yet in this session, so it doesn't hold the session.")
            else:
                notes.append(f"{check['name']} still fails ({outcome['record'].splitlines()[1]}); "
                             "it was failing before, so it doesn't hold the session.")
        state.update(results=results, fingerprint=mark)
        write_state(state_path, state)
        if holds:
            print("\n\n".join(holds), file=sys.stderr)
            if notes:
                print("\nAlso: " + " ".join(notes), file=sys.stderr)
            print("\nA check that passed earlier in this session now fails. Fix it before you finish. "
                  "If you stopped on purpose with the work unfinished, for example to ask the owner "
                  "something, for an approval or for a handoff, say so in one line and stop. If the "
                  "failure didn't come from your change, for example another session's commit or a "
                  "pull, say so in one line and stop. This check won't hold you again until it has "
                  "passed once more.", file=sys.stderr)
            return 2
        _notice(notes)
        return 0
    finally:
        release_lock(lock_path)


# Antigravity (`--format antigravity`): the edit tools in its hooks documentation, plus the older
# names its app may still send. Its hooks answer on stdout with a JSON object that always holds a
# "decision", and any exit code but 0 is ignored, so this format always exits 0.
AG_EDIT_TOOLS = {"write_file", "edit_file", "write_to_file", "replace_file_content",
                 "multi_replace_file_content", "create_file"}


def _from_antigravity(data):
    """Antigravity's payload in the shape the commands above read."""
    call = data.get("toolCall") or {}
    args = call.get("args") or {}
    workspaces = data.get("workspacePaths") or []
    cwd = data.get("cwd") or (workspaces[0] if workspaces else "") or CHECKOUT
    path = ""
    if call.get("name") in AG_EDIT_TOOLS:
        path = args.get("Path") or args.get("TargetFile") or args.get("AbsolutePath") or ""
        if path and not os.path.isabs(path):
            path = os.path.join(cwd, path)
    return {"session_id": data.get("conversationId"), "tool_input": {"file_path": path},
            "stop_hook_active": bool(data.get("continuationActive")),
            "background_tasks": data.get("fullyIdle") is False}


def _antigravity(command, data, started):
    """Run the command on Antigravity's payload. A hold becomes "continue", with the check's record as
    the reason Antigravity shows the agent; everything else lets the call or the stop go ahead."""
    import io
    if command is cmd_stop and data.get("terminationReason", "NO_TOOL_CALL") != "NO_TOOL_CALL":
        # Antigravity also calls Stop when the user cancels, on an error and at a limit. Only a turn
        # that ended on its own is checked, so a cancelled session is never sent back to work.
        print(json.dumps({"decision": "allow"}))
        return 0
    held = io.StringIO()
    real_stderr, sys.stderr = sys.stderr, held
    try:
        code = command(_from_antigravity(data), started)
    finally:
        sys.stderr = real_stderr
    if code == 2 and command is cmd_stop:
        print(json.dumps({"decision": "continue", "reason": held.getvalue().strip()}))
    else:
        if held.getvalue():
            print(held.getvalue().rstrip(), file=sys.stderr)
        print(json.dumps({"decision": "allow"}))
    return 0


def main():
    global ANTIGRAVITY
    started = time.time()
    args = sys.argv[1:]
    ANTIGRAVITY = args[1:] == ["--format", "antigravity"]
    if ANTIGRAVITY:
        args = args[:1]
    try:
        if len(args) != 1 or args[0] not in ("baseline", "stop"):
            return 0
        command = cmd_baseline if args[0] == "baseline" else cmd_stop
        if not hasattr(os, "killpg"):
            if ANTIGRAVITY:
                print(json.dumps({"decision": "allow"}))
            return 0
        data = json.load(sys.stdin)
        if not isinstance(data, dict):
            data = {}
        if ANTIGRAVITY:
            return _antigravity(command, data, started)
        return command(data, started) if data else 0
    except Exception:
        if ANTIGRAVITY:
            print(json.dumps({"decision": "allow"}))
        return 0  # fail open


if __name__ == "__main__":
    sys.exit(main())
