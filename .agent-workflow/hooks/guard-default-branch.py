#!/usr/bin/env python3
"""PreToolUse guard: no changes while this repo sits on master/main.

Installed by the workflow kit (managed: `workflow-kit sync` updates it) and wired to
Edit|Write|NotebookEdit|Bash in .claude/settings.json. Reads the tool call's JSON from stdin and
blocks (exit 2, stderr fed back to Claude) when:

- an Edit, Write or NotebookEdit targets a file inside THIS repo and the checkout containing it
  (the main checkout or a worktree under .claude/worktrees/) is on master or main; or
- a Bash command runs `git commit` in a checkout of this repo that is on master or main, or
  `git push` that would update master or main (a refspec naming it, or a bare push from it).

Every change starts on a feature branch, and only the owner updates the default branch.

Files outside this repo (scratchpad, other checkouts, memory) are never blocked, nor are the
gitignored scratch directories listed under "branch_guard_exempt" in the kit's config
(.agent-workflow/config.json, or .claude/workflow.json in the older layout). Any unexpected failure
exits 0: a broken guard must degrade to "no guard", never to "no edits".

Workspace mode (`guard-default-branch.py --workspace`): the same rules for any repository that
carries the kit and wires this guard, found from each call's target rather than from where this
script lives. `workflow-kit install-workspace-guard` copies the script to the user's hooks folder
and wires it in the user's settings with that flag, so a session started outside a repository, or
in one repository while it edits another, is guarded too. A repository qualifies when its main
checkout has the kit's lock (.agent-workflow/lock.json, or .claude/workflow.lock.json in the older
layout) that doesn't exclude this guard under either of its paths, and a .claude/settings.json that
wires it. Every other folder passes, as do bare repositories and submodules.

Antigravity (`guard-default-branch.py --format antigravity`): wired in .agents/hooks.json, it reads
Antigravity's payload and answers on stdout with {"decision": "deny" | "force_ask" | "allow", "reason": ...},
always exiting 0, because Antigravity ignores any other exit. It applies the same branch rules, and
two more that Claude Code enforces through .claude/settings.json: the kit's deny baseline (force-push,
sudo, reading the secret .env files), less any rule listed under "permissions_deny_opt_out", and an
"force_ask" before an edit under .agent-workflow/. A crash answers "allow", as above.

Known gaps: shell writes (sed -i, cat >>) are not judged, only commits and pushes are, so a shell
write on main is caught when it is committed. The command parser follows `git -C <dir>` and a
leading `cd <dir> &&`; anything cleverer (eval, scripts, aliases) passes. This hook is a backstop
for an agent following its instructions file, not a security boundary: branch protection on the
remote is.
"""

import json
import os
import re
import shlex
import subprocess
import sys

DEFAULT_BRANCHES = ("master", "main")
# Split a shell command into simple commands. Good enough for agent-written one-liners; a
# separator inside quotes can mis-split, which only ever makes the guard miss, never over-block
# on its own (each piece still has to parse as a git commit or push).
SEPARATORS = re.compile(r"&&|\|\||;|\||\n")
# git's global options that take a separate value, before the subcommand.
GIT_OPTS_WITH_VALUE = {"-C", "-c", "--git-dir", "--work-tree", "--namespace", "--exec-path"}


def _current_branch(directory: str) -> str:
    """Branch checked out in the git checkout/worktree that contains `directory`."""
    branch = subprocess.run(
        ["git", "-C", directory, "branch", "--show-current"],
        capture_output=True, text=True, timeout=10,
    ).stdout.strip()
    if not branch:  # e.g. detached HEAD or an older git without --show-current
        branch = subprocess.run(
            ["git", "-C", directory, "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    return branch


# The kit's own files are moving from .claude/ to .agent-workflow/ (docs/plans/2026-12-10-agent-workflow.md
# in the kit). Until every repository has moved, each is read at its new path first, then its old one.
LOCK_PATHS = (os.path.join(".agent-workflow", "lock.json"), os.path.join(".claude", "workflow.lock.json"))
CONFIG_PATHS = (os.path.join(".agent-workflow", "config.json"), os.path.join(".claude", "workflow.json"))
GUARD_KEYS = (".agent-workflow/hooks/guard-default-branch.py", ".claude/hooks/guard-default-branch.py")


def _read_first(repo: str, paths) -> dict:
    """The JSON object in the first of `paths` (relative to `repo`) that can be read. A file that
    exists but can't be read as an object (empty, half-written, a merge conflict) is skipped, so a
    broken new file never hides a good old one. Raises FileNotFoundError when none can be read."""
    for rel in paths:
        try:
            with open(os.path.join(repo, rel)) as f:
                data = json.load(f)
        except Exception:
            continue
        if isinstance(data, dict):
            return data
    raise FileNotFoundError(paths[0])


def _kit_checkout(directory: str):
    """Workspace mode: the top level of the checkout holding `directory`, if its repository carries
    the kit and wires this guard; otherwise None."""
    def rev_parse(*args):
        return subprocess.run(["git", "-C", directory, "rev-parse", *args],
                              capture_output=True, text=True, timeout=10).stdout.strip()
    top = rev_parse("--show-toplevel")
    common = rev_parse("--path-format=absolute", "--git-common-dir")
    if not top or not common:
        return None
    common = os.path.realpath(common if os.path.isabs(common) else os.path.join(directory, common))
    if os.path.basename(common) != ".git":
        return None  # a bare repository or a submodule
    main = os.path.dirname(common)
    try:
        lock = _read_first(main, LOCK_PATHS)
        with open(os.path.join(main, ".claude", "settings.json")) as f:
            wired = "guard-default-branch.py" in f.read()
    except Exception:
        return None
    excluded = lock.get("excluded") or []
    if not wired or any(key in excluded for key in GUARD_KEYS):
        return None
    return os.path.realpath(top)


def _exempt_dirs(repo: str) -> list:
    try:
        exempt = _read_first(repo, CONFIG_PATHS).get("branch_guard_exempt", [])
        return [d.strip("/") for d in exempt if d.strip("/")]
    except Exception:
        return []


def _inside(path: str, repo: str) -> bool:
    return path == repo or path.startswith(repo + os.sep)


_BLOCKED = []  # the reason for the last block, for answers that carry it on stdout


def _block(message: str) -> int:
    _BLOCKED.append(message)
    print(f"BLOCKED: {message}", file=sys.stderr)
    return 2


def _check_edit(tool_input: dict, repo) -> int:
    """`repo` is this script's repository, or None in workspace mode."""
    file_path = tool_input.get("file_path") or tool_input.get("notebook_path") or ""
    if not file_path:
        return 0
    real_file = os.path.realpath(file_path)
    if repo is None:
        nearest = os.path.dirname(real_file)
        while not os.path.isdir(nearest) and os.path.dirname(nearest) != nearest:
            nearest = os.path.dirname(nearest)
        repo = _kit_checkout(nearest)
        if repo is None:
            return 0
    if not real_file.startswith(repo + os.sep):
        return 0
    # Gitignored scratch the repo lists in the kit's config ("branch_guard_exempt"):
    # it can never reach a commit, so the branch says nothing about it.
    for exempt in _exempt_dirs(repo):
        if real_file.startswith(os.path.join(repo, exempt) + os.sep):
            return 0

    # Resolve the branch from the TARGET FILE's directory, not the repo root.
    # Git worktrees live under .claude/worktrees/<name>/ inside this repo, each
    # on its own branch; a subagent editing there while the main checkout sits
    # on master must be judged by the worktree's branch, not the main one's.
    # For a not-yet-existing file, walk up to the nearest existing directory.
    start_dir = os.path.dirname(real_file)
    while start_dir and not os.path.isdir(start_dir) and start_dir != repo:
        start_dir = os.path.dirname(start_dir)
    if not os.path.isdir(start_dir):
        start_dir = repo
    branch = _current_branch(start_dir)
    if branch in DEFAULT_BRANCHES:
        return _block(
            f"this repo is on '{branch}', and the working agreement is to never make changes "
            "directly on it. Create or switch to a feature branch first "
            "(e.g. `git checkout -b <descriptive-name>`), then retry this edit."
        )
    return 0


def _git_invocations(command: str, cwd: str):
    """Yield (directory, subcommand, args) for each `git ...` simple command in `command`."""
    directory = cwd
    for piece in SEPARATORS.split(command):
        try:
            words = shlex.split(piece)
        except ValueError:
            continue
        if not words:
            continue
        if words[0] == "cd" and len(words) >= 2:  # `cd <dir> && git ...`
            directory = os.path.join(directory, os.path.expanduser(words[1]))
            continue
        # Skip leading environment assignments (FOO=bar git ...).
        while words and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0]):
            words = words[1:]
        if not words or os.path.basename(words[0]) != "git":
            continue
        here = directory
        i = 1
        while i < len(words) and words[i].startswith("-"):
            opt = words[i]
            if opt in GIT_OPTS_WITH_VALUE and i + 1 < len(words):
                if opt == "-C":
                    here = os.path.join(here, os.path.expanduser(words[i + 1]))
                i += 2
            else:
                i += 1
        if i < len(words):
            yield here, words[i], words[i + 1:]


def _push_targets_default(args: list, branch: str) -> bool:
    """Whether `git push <args>`, run on `branch`, would update master or main."""
    positional = [a for a in args if not a.startswith("-")]
    refspecs = positional[1:]  # positional[0] is the remote
    if not refspecs:
        # A bare push sends the current branch (push.default simple/current/upstream).
        return branch in DEFAULT_BRANCHES and "--tags" not in args
    for spec in refspecs:
        spec = spec.lstrip("+")
        dest = spec.split(":", 1)[1] if ":" in spec else spec
        if dest in ("HEAD", "@") and branch in DEFAULT_BRANCHES:
            return True
        if dest.removeprefix("refs/heads/") in DEFAULT_BRANCHES:
            return True
    return False


def _check_bash(tool_input: dict, cwd: str, repo) -> int:
    """`repo` is this script's repository, or None in workspace mode."""
    command = tool_input.get("command") or ""
    if "git" not in command or ("commit" not in command and "push" not in command):
        return 0  # fast path: most shell commands never reach git
    for directory, sub, args in _git_invocations(command, cwd):
        if sub not in ("commit", "push"):
            continue
        real_dir = os.path.realpath(directory)
        if not os.path.isdir(real_dir):
            continue
        if repo is not None and not _inside(real_dir, repo):
            continue
        if repo is None and _kit_checkout(real_dir) is None:
            continue
        branch = _current_branch(real_dir)
        if sub == "commit" and branch in DEFAULT_BRANCHES:
            return _block(
                f"this checkout is on '{branch}', and the working agreement is to never commit "
                "directly on it. Create a feature branch (`git checkout -b <descriptive-name>`; "
                "your uncommitted changes come with you), then commit there."
            )
        if sub == "push" and _push_targets_default(args, branch):
            return _block(
                "this push would update the default branch, which only the owner does "
                "(through a pull request). Push a feature branch and open a pull request instead."
            )
    return 0


# Antigravity (`--format antigravity`). Its hooks read a different payload and must answer on stdout
# with a JSON object that always holds a "decision"; any other exit code is ignored, so this format
# always exits 0. Tool names are those in Antigravity's hooks documentation, plus the older names its
# app may still send.
AG_SHELL_TOOLS = {"run_command"}
AG_EDIT_TOOLS = {"write_file", "edit_file", "write_to_file", "replace_file_content",
                 "multi_replace_file_content", "create_file"}
AG_READ_TOOLS = {"read_file", "view_file"}

# The kit's deny baseline, the same rules Claude Code gets in .claude/settings.json and under the same
# names, so one "permissions_deny_opt_out" list in the kit's config drops a rule in both tools.
# Claude Code enforces these itself; here only this hook does, and a hook can fail open.
AG_ENV_FILES = (("Read(**/.env)", ".env"), ("Read(**/.env.local)", ".env.local"),
                ("Read(**/.env.*.local)", ".env.*.local"), ("Read(**/.env.production)", ".env.production"))
AG_ASK_EDIT = "Edit(**/.agent-workflow/**)"


def _opt_outs(repo: str) -> set:
    try:
        return set(_read_first(repo, CONFIG_PATHS).get("permissions_deny_opt_out", []))
    except Exception:
        return set()


def _denied_command(command: str, skip: set):
    """The deny rule a shell command breaks, or None. Like Claude Code's prefix rules, each simple
    command is matched from its first word: a speed bump, not a boundary."""
    for piece in SEPARATORS.split(command):
        try:
            words = shlex.split(piece)
        except ValueError:
            continue
        while words and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0]):
            words = words[1:]
        if not words:
            continue
        if words[0] == "sudo" and "Bash(sudo *)" not in skip:
            return "Bash(sudo *)"
        if words[:2] == ["git", "push"] and len(words) >= 3 and words[2] in ("--force", "-f"):
            rule = f"Bash(git push {words[2]})" if len(words) == 3 else f"Bash(git push {words[2]} *)"
            if rule not in skip:
                return rule
    return None


def _denied_read(path: str, skip: set):
    import fnmatch
    name = os.path.basename(path)
    for rule, pattern in AG_ENV_FILES:
        if rule not in skip and fnmatch.fnmatchcase(name, pattern):
            return rule
    return None


def _answer(decision: str, reason: str = "") -> int:
    print(json.dumps({"decision": decision, **({"reason": reason} if reason else {})}))
    return 0


def _antigravity(data: dict, repo: str) -> int:
    call = data.get("toolCall") or {}
    name, args = call.get("name") or "", call.get("args") or {}
    workspaces = data.get("workspacePaths") or []
    cwd = data.get("cwd") or (workspaces[0] if workspaces else "") or repo
    skip = _opt_outs(repo)
    if name in AG_SHELL_TOOLS:
        command = args.get("CommandLine") or ""
        if args.get("Cwd"):  # an older argument the app may still send
            cwd = args["Cwd"] if os.path.isabs(args["Cwd"]) else os.path.join(cwd, args["Cwd"])
        rule = _denied_command(command, skip)
        if rule:
            return _answer("deny", f"BLOCKED: the kit's deny baseline refuses this command ({rule}). "
                                   "A repository drops the rule by listing it under permissions_deny_opt_out "
                                   "in .agent-workflow/config.json.")
        if _check_bash({"command": command}, cwd, repo):
            return _answer("deny", f"BLOCKED: {_BLOCKED[-1]}")
        return _answer("allow")
    path = args.get("Path") or args.get("TargetFile") or args.get("AbsolutePath") or ""
    if path and not os.path.isabs(path):
        path = os.path.join(cwd, path)
    if name in AG_READ_TOOLS:
        rule = _denied_read(path, skip)
        if rule:
            return _answer("deny", f"BLOCKED: the kit's deny baseline keeps this file out of reach ({rule}): "
                                   "it holds real secrets. Use the tracked template, such as .env.example.")
        return _answer("allow")
    if name in AG_EDIT_TOOLS and path:
        if _check_edit({"file_path": path}, repo):
            return _answer("deny", f"BLOCKED: {_BLOCKED[-1]}")
        real = os.path.realpath(path)
        if (AG_ASK_EDIT not in skip and _inside(real, repo)
                and ".agent-workflow" in os.path.relpath(real, repo).split(os.sep)):
            # "force_ask" prompts even when the user chose "Always Allow" before, as Claude Code's
            # ask rule does over its allow rules.
            return _answer("force_ask", "This edits the workflow kit's own folder, whose config holds the shell "
                                  "commands the Stop checks run. Allow it only if you meant to change them.")
    return _answer("allow")


def main() -> int:
    if "--format" in sys.argv[1:] and "antigravity" in sys.argv[1:]:
        try:
            data = json.load(sys.stdin)
            repo = os.path.realpath(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
            return _antigravity(data if isinstance(data, dict) else {}, repo)
        except Exception:
            return _answer("allow")  # fail open, as below: a broken guard must never block all editing
    try:
        data = json.load(sys.stdin)
        tool_input = data.get("tool_input") or {}
        # The repo this guard protects = the repo the script lives in, except in workspace mode,
        # where each call's target names its own repository.
        repo = None if "--workspace" in sys.argv[1:] else os.path.realpath(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
        if data.get("tool_name") == "Bash":
            return _check_bash(tool_input, data.get("cwd") or os.getcwd(), repo)
        return _check_edit(tool_input, repo)
    except Exception:
        return 0  # fail open — a broken guard must never block all editing


if __name__ == "__main__":
    sys.exit(main())
