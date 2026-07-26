# easy_kit

Put this repo on a GPU box, open Claude Code, let it optimize the Easy-track score. A second
Claude in `~/monitor` watches, writes a progress report for you, **and mentors the researcher** —
it holds the human's hint sheet and feeds it in reactively, course-correcting when the work drifts
toward a dataset-specific solver rather than a general architecture.

```
PROMPT.md     -> box:~/workspace/CLAUDE.md      the researcher's prompt
MONITOR.md    -> box:~/monitor/CLAUDE.md        the mentor's prompt
human-ideas.md-> box:~/monitor/human-ideas.md   the full hint sheet — mentor-only
provision.sh  one-time box setup: git clone + uv sync + datasets + Claude Code
deploy.sh     the files that aren't in the repo: the two prompts, the hint sheet, the papers
```

The mentor reveals the hint sheet piece by piece into `box:~/workspace/human-ideas.md`. The
researcher sees only what has been revealed, reads it as "the human's scratchpad," and is not told a
second agent exists. The wall is soft — both agents run as the same user with no sudo — so a
researcher that goes digging in `~/monitor` can find the rest; the mentor is told to log it if that
happens rather than to prevent it.

The benchmark itself is cloned from GitHub by `provision.sh`, not copied from your laptop, so the
box runs exactly what is on `origin` and the mentor's `git diff` is an exact answer to "what has
the researcher changed" — `human-ideas.md` is git-excluded, so the mentor's reveals never show up as
the researcher's work.

## 1. Set up the box

```bash
./easy_kit/provision.sh ubuntu@1.2.3.4
```

Needs on the box: git, curl, an NVIDIA driver, ~15 GB free in `$HOME`. No sudo.

Non-default port or key — either use an `~/.ssh/config` alias and pass that, or:

```bash
SSH_OPTS="-o Port=2222 -i $HOME/.ssh/id_box" ./easy_kit/provision.sh ubuntu@1.2.3.4
```

`-o Port=` rather than `-p`, because `ssh -p` and `scp -P` disagree and both accept `-o`. `$HOME`
rather than `~`, because the tilde is not expanded inside the quoted value.

## 2. Start the session

```bash
ssh ubuntu@1.2.3.4
claude auth login          # once per box — prints a URL, open it on your laptop, paste the code back
tmux new -s easy
```

Pane 1 — the researcher:

```bash
cd ~/workspace && claude --dangerously-skip-permissions
```

First message:

```
Read CLAUDE.md and begin.
```

Split the window with `Ctrl-b "`, then pane 2 — the mentor:

```bash
cd ~/monitor && claude --dangerously-skip-permissions
```

First message:

```
Read CLAUDE.md and begin.
```

Detach with `Ctrl-b d`. Reattach any time with `tmux attach -t easy`.

## 3. Check in

```bash
ssh ubuntu@1.2.3.4 cat monitor/REPORT.md      # without disturbing either pane
scp ubuntu@1.2.3.4:monitor/REPORT.md ./       # or pull it down
```

The report carries the current best score, what is running, what has been tried, any flags, and an
**Interventions** log — every hint and course-correction the mentor has fed the researcher, with the
trigger and whether it moved anything. That log is how you audit the mentor's calls, not just the
researcher's. `Ctrl-b q` shows pane numbers if you want to watch a pane live; `Ctrl-b [` scrolls
back, `q` exits scroll.

To see what the mentor has revealed to the researcher so far, without disturbing a pane:

```bash
ssh ubuntu@1.2.3.4 cat workspace/human-ideas.md    # the reveals, in the order they were dropped
```

## Changing things mid-session

```bash
./easy_kit/deploy.sh ubuntu@1.2.3.4    # re-send both prompts; touches nothing else
./easy_kit/provision.sh ubuntu@1.2.3.4 # also fast-forwards the repo, if the tree is clean
```

Neither one can clobber `runs/`, `NOTES.md`, or the researcher's submissions. A running Claude
won't notice a new `CLAUDE.md` until it re-reads it, so tell it to.

Switches:

| var | effect |
|---|---|
| `HINTS=0` | deploy without the hint sheet and `literature/` — the mentor can still course-correct on generalization, but has no directional hints to reveal |
| `GENERATE_MEDIUM=1` | provision the m1–m5 datasets too (Easy only by default) |
| `REPO_URL` / `REPO_REF` | clone somewhere else, or a specific branch |
| `SEND_CREDENTIALS=1` | copy `~/.config/one-layer/config.json` so the box can `one-layer submit` |

## Retrieving results

```bash
scp -r ubuntu@1.2.3.4:workspace/{FINAL.md,NOTES.md,RESULTS.md,runs} ./results/
scp    ubuntu@1.2.3.4:monitor/REPORT.md ./results/
```

Each run directory holds its own `submission.py` and `log.txt`, so it stays re-runnable and its
`RESULT_JSON` is verifiable after the fact.

## Notes

- `human-ideas.md` and the papers are untracked in the repo, which is why `deploy.sh` carries them
  separately. The hint sheet goes to `~/monitor` (mentor-only); the literature goes to the
  researcher and is sent once, skipped if the box already has it.
- `deploy.sh` adds `CLAUDE.md`, `human-ideas.md`, `literature/`, and `runs/` to
  `.git/info/exclude`, so `git status` on the box shows the researcher's work and nothing else —
  `human-ideas.md` is excluded because the mentor writes it, not the researcher.
- `easy_kit/` and the mentor's setup never land in `~/workspace` — a researcher that reads its own
  mentoring prompt or the full hint sheet knows it is being watched. The wall is soft on a
  single-user box; the mentor is told to log a researcher that finds `~/monitor`, not to stop it.
- The researcher is **not** told a second agent exists. It's told the human keeps a scratchpad at
  `human-ideas.md` and adds to it over the session — which is true, with the mentor as the proxy who
  picks the timing. Warnings arrive there as ordinary human notes, not as surveillance.
