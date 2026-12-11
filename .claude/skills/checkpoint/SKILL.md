---
name: checkpoint
description: Verify a completed step before calling it done — typecheck, tests, build and the workflow check, then a live check of anything observable. Use after integrating a step, at a milestone boundary, and before asking for review or a merge.
---

# Checkpoint

Run every stage; do not skip one because the change "looks safe". Take the commands from the
**Commands** section of the instructions file (`AGENTS.md`, or `CLAUDE.md` in Claude Code). If a
stage has no command there, say so and skip it.

First, make sure the checkout holds no work from an unattended agent, which is read as a diff only
(`.claude/rules/unattended-agent-prs.md`). Check by hand, with D the default branch's full
remote-tracking ref, such as `refs/remotes/origin/main` (a short name could be a tag). In a
repository with no remote, D is the local default branch by full ref (the one the instructions file
names, else whichever of `refs/heads/main` or `refs/heads/master` exists; if you can't tell, stop).

- `git branch --show-current` must not start with `agent/` or `copilot/`.
- With no remote, `git branch --list 'agent/*' 'copilot/*'` must print nothing: a local D
  has no review gate, so any such branch may already be merged into it.
- If `git rev-list --count D..HEAD` is above 0, run
  `git branch -a --format='%(refname)' $(git rev-list D..HEAD | sed 's/^/--contains=/')`.
  It lists, by full ref so a tag can't disguise one, every branch that holds a commit not yet in
  D. No line may start with `refs/heads/agent/` or `refs/heads/copilot/`, and no line under
  `refs/remotes/` may contain `/agent/` or `/copilot/` (a remote's name may hold a slash).

If one does, or you cannot tell, stop without running any stage and say which branch: that work's
builds and tests run in its CI (`gh pr checks <n>`). Stop too if you know the work came from such
a pull request: the check only sees branches that still exist. A branch an agent started from your
own work lists your commits too. Go on then only if you can match every commit in `D..HEAD` by its
hash to one you or the lead you work for made (`git reflog` lists your own `commit:` entries),
never by author name, and say so.

1. **Typecheck / lint**, if the project has one.
2. **Tests**: the full suite.
3. **Build**, if the project has a build step.
4. **Workflow check**: `python3 .agent-workflow/check.py` (instructions budget, skills, rules,
   decisions, plans).

If any stage fails, stop and report it with its check record (below). Do not move to the next
stage, and do not describe the step as done.

5. **Live check**, only if the step changed something observable in a running surface (a page, a
   server, a CLI's output). Start it the way the instructions file describes, exercise the change,
   and check logs and the console for errors. For changes nothing can render yet, skip this and say
   why.

## Report

For a stage skipped because the instructions file names no command for it, write one line saying so.
Report each stage that ran as a check record: the command, its exit status and its last lines, up to
five for a pass and up to twenty for a failure.

```text
$ python3 -m unittest
exit 0
Ran 212 tests in 4.031s

OK
```

For a live check, the record is what you ran or opened and what you saw, in a line or two. Before
copying output, cut any line that shows a token, a key or an environment value, and shorten
home-folder paths to `~`. Pull request descriptions in public repositories are public.

Put the records together in one block, then end with one line: is the step verified? If it is, say
this is a good point to commit. Paste that block, unchanged, at the end of the pull request
description, and in a full-level plan into the completion summary's `Checks:` field. A claim that
work is done carries its records; "tests pass" on its own is not evidence.
