#!/usr/bin/env python3
"""Check that the workflow's docs and config agree with themselves.

    python3 .agent-workflow/check.py            # from the repository root
    python3 .agent-workflow/check.py --root DIR

Copied into the repository by the workflow kit (managed: `workflow-kit sync` updates it). Run it
in CI or a test so a broken rule fails a build rather than relying on anyone to remember it.
Budgets come from `.agent-workflow/config.json`. Standard library only; exit 1 on any failure.

Checks (the tools come from the kit's lock; without one, Claude Code alone):
- With Claude Code: CLAUDE.md exists and stays under its byte budget (it loads in every session).
- With Antigravity: AGENTS.md exists, and it and each always-on rule in .agents/rules/ stay under
  24,000 bytes with their `@[label](path)` includes expanded, which is where Antigravity cuts them.
- With both: CLAUDE.md starts with `@AGENTS.md`, and the two files together stay under the budget.
- Every skill in .claude/skills/ and .agents/skills/ has a name matching its directory and a
  description, and is named in backticks in CLAUDE.md, AGENTS.md or an agent file (an unnamed
  skill is never opened). A skill in both folders has identical copies.
- Every path-scoped rule in .claude/rules/ has a strict `paths:` header whose fixed prefixes exist
  (a header that fails to parse makes the rule load in every session instead). Every rule in
  .agents/rules/ has a header with a known `trigger:`.
- docs/decisions.md, if present: under its byte budget, lines within the length limit, each theme
  heading names an existing detail file, each detail file under its own budget when one is set
  (entries that no longer apply move to docs/decisions/archive/, which is not checked); every
  detail entry opens with a status line; every index line is claimed by an entry marked
  `live, indexed`, and every claim names an index line.
- docs/plans/README.md, if present: its "Active plans" list agrees with each dated plan's
  `Status:` line (a closed plan is not listed; an open one is).
- "stop_checks" in .agent-workflow/config.json, if present: a non-empty list of checks, each with a
  name, a command and a positive timeout_seconds of at most 60, adding up to no more than 120.
- Once a repository has no stubs at the old script paths (it dropped them, or never had them),
  CLAUDE.md, AGENTS.md and the config name no path from the kit's old layout in .claude/.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

DEFAULTS = {
    "claude_md_max_bytes": 14336,
    "decisions_index_max_bytes": 20000,
    "decisions_line_max_chars": 250,
    "decisions_theme_max_bytes": 0,  # 0 = no cap; new repositories are seeded with 40960
}
STATUS = re.compile(
    r"^\*\*Status:\*\* (live, indexed|live, not indexed|superseded by \d{4}-\d{2}-\d{2}"
    r"|superseded|withdrawn|record)(?: — (.+))?$"
)
INDEX_LINE = re.compile(r"^- (\d{4}-\d{2}(?:-\d{2})?) — ")
HEADING = re.compile(r"^## (\d{4}-\d{2}(?:-\d{2})?) — ")
TERMINAL = re.compile(r"^(Done|Closed|Superseded|Shelved)\b", re.I)
ANTIGRAVITY_FILE_MAX_BYTES = 24000  # Antigravity cuts an instructions or rule file here
INCLUDE = re.compile(r"@\[[^\]]*\]\(([^)\s]+)\)")  # Antigravity's include: @[label](path)
TRIGGERS = ("always_on", "manual", "model_decision", "glob")
STOP_CHECKS_CAP_SECONDS = 120  # CAP_SECONDS in .agent-workflow/hooks/stop-checks.py
STOP_CHECK_MAX_SECONDS = 60    # PER_CHECK_SECONDS there
# Paths of the kit's old layout (OLD_PATHS in workflow-kit).
OLD_PATHS = (".claude/workflow.lock.json", ".claude/workflow.json", ".claude/workflow/check.py",
             ".claude/workflow/gc.py", ".claude/hooks/guard-default-branch.py",
             ".claude/hooks/stop-checks.py", ".claude/review-checklists.md")


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def fail(self, check: str, detail: str) -> None:
        self.failures.append(f"{check}: {detail}")


def frontmatter(text: str) -> str | None:
    text = text.replace("\r\n", "\n")
    m = re.match(r"^---\n(.*?)\n---(?:\n|$)", text, re.S)
    return m.group(1) if m else None


def repo_tools(root: Path) -> set:
    for rel in (".agent-workflow/lock.json", ".claude/workflow.lock.json"):
        try:
            lock = json.loads((root / rel).read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if isinstance(lock, dict):
            return {t for t in (lock.get("tools") or []) if t in ("claude", "antigravity")} or {"claude"}
    return {"claude"}


def expanded_size(path: Path, root: Path, r: Report, depth: int = 0) -> int:
    """A file's size in bytes with its `@[label](path)` includes expanded, as Antigravity counts it."""
    data = path.read_bytes()
    size = len(data)
    for m in INCLUDE.finditer(data.decode("utf-8", "replace")):
        included = path.parent / m.group(1)
        if not included.is_file():
            r.fail("includes", f"{path.relative_to(root)} includes `{m.group(1)}`, which does not exist")
        elif depth < 4:
            size += expanded_size(included, root, r, depth + 1) - len(m.group(0).encode())
    return size


def check_expanded(path: Path, root: Path, r: Report) -> None:
    size = expanded_size(path, root, r)
    if size > ANTIGRAVITY_FILE_MAX_BYTES:
        r.fail(str(path.relative_to(root)), f"{size} bytes with its includes expanded, over the "
               f"{ANTIGRAVITY_FILE_MAX_BYTES} at which Antigravity cuts it")


def check_instructions(root: Path, cfg: dict, tools: set, r: Report) -> None:
    claude, agents = root / "CLAUDE.md", root / "AGENTS.md"
    budget = cfg["claude_md_max_bytes"]
    if "claude" in tools:
        if not claude.exists():
            r.fail("CLAUDE.md", "missing")
        elif "antigravity" in tools:
            lines = [line.strip() for line in claude.read_text(encoding="utf-8-sig").splitlines()]
            if next((line for line in lines if line), "") != "@AGENTS.md":
                r.fail("CLAUDE.md", "with Antigravity named too, its first line must be `@AGENTS.md`, "
                       "which imports the shared instructions (`workflow-kit split-instructions --apply`)")
            if agents.exists():
                size = claude.stat().st_size + agents.stat().st_size
                if size > budget:
                    r.fail("CLAUDE.md", f"with AGENTS.md, {size} bytes, over the {budget} budget: cut "
                                        "always-on text, or move procedures to a skill")
        elif claude.stat().st_size > budget:
            r.fail("CLAUDE.md", f"{claude.stat().st_size} bytes, over the {budget} budget: "
                                "cut always-on text, or move procedures to a skill")
    if "antigravity" in tools:
        if not agents.exists():
            r.fail("AGENTS.md", "missing: Antigravity reads the repository's instructions there")
        else:
            check_expanded(agents, root, r)
        rules = root / ".agents/rules"
        for rule in sorted(rules.rglob("*.md")) if rules.is_dir() else []:
            fm = frontmatter(rule.read_text(encoding="utf-8-sig")) or ""
            if re.search(r"^trigger: *always_on *$", fm, re.M):
                check_expanded(rule, root, r)


def check_skills(root: Path, tools: set, r: Report) -> None:
    texts = [(root / name).read_text(encoding="utf-8-sig") for name in ("CLAUDE.md", "AGENTS.md")
             if (root / name).exists()]
    for agents in (root / ".claude/agents", root / ".agents/agents"):
        if agents.is_dir():
            texts += [p.read_text(encoding="utf-8-sig") for p in sorted(agents.glob("*.md"))]
    text = "\n".join(texts)
    # Other tools use .agents/ too, so it is checked only for a repository that names Antigravity.
    folders = (".claude/skills", ".agents/skills") if "antigravity" in tools else (".claude/skills",)
    for folder in folders:
        skills_dir = root / folder
        if not skills_dir.is_dir():
            continue
        for skill in sorted(p for p in skills_dir.iterdir() if p.is_dir()):
            file = skill / "SKILL.md"
            label = skill.name if folder == ".claude/skills" else f"{folder}/{skill.name}"
            if not file.exists():
                r.fail("skills", f"{label}: missing SKILL.md")
                continue
            fm = frontmatter(file.read_text(encoding="utf-8-sig")) or ""
            if not re.search(rf"^name: *[\"']?{re.escape(skill.name)}[\"']? *$", fm, re.M):
                r.fail("skills", f"{label}: frontmatter `name:` must match its directory")
            if not re.search(r"^description: \S", fm, re.M):
                r.fail("skills", f"{label}: frontmatter needs a `description:`")
            if f"`{skill.name}`" not in text:
                r.fail("skills", f"{label}: not named in backticks in CLAUDE.md, AGENTS.md or an agent "
                                 "file, so nothing tells an agent to load it")
            other = root / ".agents/skills" / skill.name / "SKILL.md"
            if folder == ".claude/skills" and "antigravity" in tools and other.exists() and (
                    file.read_bytes().replace(b"\r\n", b"\n") != other.read_bytes().replace(b"\r\n", b"\n")):
                r.fail("skills", f"{skill.name}: the copies in .claude/skills/ and .agents/skills/ differ; "
                                 "a repository that edits a skill edits both copies")


def check_rules(root: Path, tools: set, r: Report) -> None:
    rules_dir = root / ".claude/rules"
    for rule in sorted(rules_dir.rglob("*.md")) if rules_dir.is_dir() else []:
        name = rule.relative_to(rules_dir)
        fm = frontmatter(rule.read_text(encoding="utf-8-sig"))
        if fm is None:
            continue  # no header: loads in every session, which is allowed
        first, *items = fm.split("\n")
        if first != "paths:" or not items or not all(
            re.match(r'^ {2}- "[^"]+"$', line) for line in items
        ):
            r.fail("rules", f"{name}: header must be `paths:` then lines of `  - \"glob\"`")
            continue
        for line in items:
            glob = re.match(r'^ {2}- "([^"]+)"$', line).group(1)
            prefix = re.split(r"[*?[{]", glob)[0].rstrip("/")
            if prefix and not (root / prefix).exists():
                r.fail("rules", f"{name}: `{glob}` names `{prefix}`, which does not exist")
    agents_rules = root / ".agents/rules"
    if "antigravity" not in tools:
        return  # another tool's rules folder
    for rule in sorted(agents_rules.rglob("*.md")) if agents_rules.is_dir() else []:
        fm = frontmatter(rule.read_text(encoding="utf-8-sig")) or ""
        m = re.search(r"^trigger: *(\S+) *$", fm, re.M)
        if not m or m.group(1) not in TRIGGERS:
            r.fail("rules", f".agents/rules/{rule.relative_to(agents_rules)}: needs a header with "
                            f"`trigger:` set to one of {', '.join(TRIGGERS)}")


def check_decisions(root: Path, cfg: dict, r: Report) -> None:
    index_path = root / "docs/decisions.md"
    if not index_path.exists():
        return
    index = index_path.read_text(encoding="utf-8-sig")
    size = len(index.encode())
    if size > cfg["decisions_index_max_bytes"]:
        r.fail("decisions", f"index is {size} bytes, over {cfg['decisions_index_max_bytes']}: "
                            "prune lines (set their entries to `live, not indexed`)")
    named: set[str] = set()
    for line in index.split("\n"):
        if re.match(r"^- \d{4}-", line) and not INDEX_LINE.match(line):
            r.fail("decisions", f"index line not in `- YYYY-MM-DD — text` form: {line[:70]}")
        if INDEX_LINE.match(line) and len(line) > cfg["decisions_line_max_chars"]:
            r.fail("decisions", f"line over {cfg['decisions_line_max_chars']} chars: {line[:70]}…")
    for section in re.split(r"^(?=## )", index, flags=re.M):
        m = re.match(r"^## .*`docs/decisions/([\w-]+\.md)`", section)
        if not m:
            stray = [l for l in section.split("\n") if INDEX_LINE.match(l)]
            if stray:
                r.fail("decisions", f"index line under a heading that names no theme file: "
                                    f"{stray[0][:60]}")
            continue
        file = m.group(1)
        named.add(file)
        dates = [d.group(1) for d in (INDEX_LINE.match(l) for l in section.split("\n")) if d]
        detail = root / "docs/decisions" / file
        if not detail.exists():
            r.fail("decisions", f"theme heading names {file}, which does not exist")
            continue
        text = detail.read_text(encoding="utf-8-sig")
        cap = cfg.get("decisions_theme_max_bytes") or 0
        if cap and len(text.encode()) > cap:
            size = len(text.encode())
            r.fail("decisions", f"{file} is {size} bytes, over {cap}: move superseded, withdrawn "
                                f"and record entries to docs/decisions/archive/{file}, which "
                                "nothing loads or checks")
        lines = text.split("\n")
        claims: list[tuple[int, str]] = []
        for i, line in enumerate(lines):
            h = HEADING.match(line)
            if not h:
                continue
            nxt = next((l for l in lines[i + 1:] if l.strip()), "")
            s = STATUS.match(nxt)
            if not s:
                r.fail("decisions", f"{file}:{i + 1}: entry must open with a valid `**Status:**` "
                                    f"line, found: {nxt[:60]}")
                continue
            if s.group(1) != "live, indexed":
                continue
            note = s.group(2) or ""
            pointed = re.findall(r"under the (\d{4}-\d{2}-\d{2}) line", note)
            own = [] if note.startswith("under ") else [h.group(1)]
            claims += [(i + 1, d) for d in own + pointed]
        claimed = {d for _, d in claims}
        for d in dates:
            if d not in claimed:
                r.fail("decisions", f"{file}: index line {d} has no entry marked `live, indexed`")
        for line_no, d in claims:
            if d not in dates:
                r.fail("decisions", f"{file}:{line_no}: marked `live, indexed` for {d}, but the "
                                    "index has no line of that date")
    theme_dir = root / "docs/decisions"
    if theme_dir.is_dir():
        for p in sorted(theme_dir.glob("*.md")):
            if p.name not in named:
                r.fail("decisions", f"{p.name} is not named by any heading in docs/decisions.md")


def check_plans(root: Path, r: Report) -> None:
    plans = root / "docs/plans"
    readme = plans / "README.md"
    if not readme.exists():
        return
    text = readme.read_text(encoding="utf-8-sig")
    parts = re.split(r"^## Active plans$", text, flags=re.M)
    if len(parts) < 2:
        r.fail("plans", "README.md has no `## Active plans` section")
        return
    active = parts[1].split("\n## ")[0]
    listed = re.findall(r"^- `([^`]+\.md)`", active, re.M)
    status = {}
    for p in sorted(plans.glob("*.md")):
        if not re.match(r"^\d{4}-\d{2}-\d{2}-.+\.md$", p.name) or p.name.endswith("-log.md"):
            continue
        head = "\n".join(p.read_text(encoding="utf-8-sig").split("\n")[:12])
        m = re.search(r"^- \*\*Status:\*\*\s*(.*)$", head, re.M)
        if not m:
            r.fail("plans", f"{p.name}: no `- **Status:**` line in its header")
            continue
        status[p.name] = m.group(1).replace("*", "").strip()
    for name in listed:
        if name not in status:
            r.fail("plans", f"active list names {name}, which is not a dated plan here")
        elif TERMINAL.match(status[name]):
            r.fail("plans", f"{name} is listed as active but its status is: {status[name][:40]}")
    for name, s in status.items():
        if not TERMINAL.match(s) and name not in listed:
            r.fail("plans", f"{name} is open ({s[:30]}) but missing from the active list")


def check_stop_checks(cfg: dict, r: Report) -> None:
    if "stop_checks" not in cfg:
        return
    checks = cfg["stop_checks"]
    if not isinstance(checks, list) or not checks:
        r.fail("stop_checks", "must be a non-empty list (or leave the key out to turn the checks off)")
        return
    total = 0.0
    for i, check in enumerate(checks, 1):
        if not isinstance(check, dict):
            r.fail("stop_checks", f"check {i} must be an object")
            continue
        for field in ("name", "command"):
            value = check.get(field)
            if not isinstance(value, str) or not value.strip():
                r.fail("stop_checks", f"check {i} needs a non-empty {field!r}")
        timeout = check.get("timeout_seconds", 60)
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0:
            r.fail("stop_checks", f"check {i} needs a positive 'timeout_seconds'")
        elif timeout > STOP_CHECK_MAX_SECONDS:
            r.fail("stop_checks", f"check {i} has a timeout over {STOP_CHECK_MAX_SECONDS}s; pick a quicker check")
        else:
            total += timeout
    if total > STOP_CHECKS_CAP_SECONDS:
        r.fail("stop_checks", f"timeouts add up to {total:g}s, over the {STOP_CHECKS_CAP_SECONDS}s cap; "
               "pick a quicker subset")


def check_old_paths(root: Path, cfg_path: Path, r: Report) -> None:
    lock_path = root / ".agent-workflow/lock.json"
    try:
        lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return  # the old layout, or no kit lock: nothing has moved
    if not isinstance(lock, dict):
        return
    if lock.get("legacy"):
        return  # the stubs still answer at the old paths
    for path in (root / "CLAUDE.md", root / "AGENTS.md", cfg_path):
        if not path.is_file():
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            old = next((old for old in OLD_PATHS if old in line), None)
            if old:
                r.fail("old paths", f"{path.relative_to(root)}:{n} names {old}, which the kit moved "
                                    "to .agent-workflow/")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".")
    root = Path(parser.parse_args().root).resolve()
    # Earlier kits kept the config at .claude/workflow.json; a repository not yet moved still does.
    cfg_path = next((p for p in (root / ".agent-workflow/config.json", root / ".claude/workflow.json")
                     if p.exists()), root / ".claude/workflow.json")
    cfg = {**DEFAULTS, **(json.loads(cfg_path.read_text(encoding="utf-8-sig")) if cfg_path.exists() else {})}
    r = Report()
    tools = repo_tools(root)
    check_instructions(root, cfg, tools, r)
    check_skills(root, tools, r)
    check_rules(root, tools, r)
    check_decisions(root, cfg, r)
    check_plans(root, r)
    check_stop_checks(cfg, r)
    check_old_paths(root, cfg_path, r)
    for failure in r.failures:
        print(f"FAIL {failure}")
    if not r.failures:
        print("workflow check: all passed")
    return 1 if r.failures else 0


if __name__ == "__main__":
    sys.exit(main())
