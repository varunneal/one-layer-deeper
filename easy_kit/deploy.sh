#!/usr/bin/env bash
# Land the laptop-side payload on a box that provision.sh has already set up.
#
#   ./easy_kit/deploy.sh ubuntu@217.18.55.15
#   SSH_OPTS="-o Port=2222 -i $HOME/.ssh/id_box" ./easy_kit/deploy.sh ubuntu@host
#   HINTS=0 ./easy_kit/deploy.sh ubuntu@host       # prompts only, no hint sheet or papers
#
# Everything here is a file that is NOT in the GitHub repo, which is exactly why it needs a
# transport of its own:
#
#   ~/workspace/CLAUDE.md        the researcher's prompt   (PROMPT.md)
#   ~/workspace/literature/      the papers, unzipped
#   ~/monitor/CLAUDE.md          the mentor's prompt       (MONITOR.md)
#   ~/monitor/human-ideas.md     the full hint sheet       (mentor-only; NOT sent to the researcher)
#
# The repo itself is cloned from GitHub by provision.sh — it never travels from your laptop, so the
# box runs exactly what is on origin and `git diff` there means something.
#
# The mentor's prompt AND the hint sheet stay OUT of ~/workspace on purpose. The mentor holds the
# full hint sheet in ~/monitor and reveals pieces into ~/workspace/human-ideas.md over the session,
# reactively; the researcher sees only what has been revealed, as "the human's scratchpad," and does
# not know a second agent exists. A researcher that reads its own mentoring setup knows it is being
# watched — hence the wall, soft as it is on a single-user box.
#
# Safe to re-run at any point, including mid-session: it overwrites the two prompts and nothing
# else the researcher could have touched.
#
# Extra ssh arguments go in $SSH_OPTS, in `-o Key=value` form: ssh and scp disagree on the port flag
# (-p vs -P) but both accept `-o Port=`. Use $HOME rather than ~ inside SSH_OPTS — the tilde is not
# expanded inside the quoted value. An ~/.ssh/config Host alias works too — pass the alias as the
# destination and leave SSH_OPTS empty.
set -euo pipefail

HOST="${1:?usage: deploy.sh user@host}"
read -r -a SSH_OPTS <<< "-o StrictHostKeyChecking=no ${SSH_OPTS:-}"

KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$KIT")"

ssh "${SSH_OPTS[@]}" "$HOST" 'mkdir -p ~/workspace/runs ~/monitor'

echo "==> prompts"
scp -q "${SSH_OPTS[@]}" "$KIT/PROMPT.md"  "$HOST:workspace/CLAUDE.md"
scp -q "${SSH_OPTS[@]}" "$KIT/MONITOR.md" "$HOST:monitor/CLAUDE.md"

if [[ "${HINTS:-1}" == 1 ]]; then
    # The hint sheet lands in the MENTOR's directory, not the researcher's. The mentor reveals it
    # into ~/workspace/human-ideas.md piece by piece; the researcher never receives the full sheet.
    [[ -f "$REPO/human-ideas.md" ]] && scp -q "${SSH_OPTS[@]}" "$REPO/human-ideas.md" "$HOST:monitor/human-ideas.md"

    # The papers ship as a zip with an absolute path baked in. Flatten it here, then send it once —
    # 17 MB of PDFs is not worth re-copying on every prompt tweak.
    if [[ -f "$REPO/LoopFormers.zip" ]] && ! ssh "${SSH_OPTS[@]}" "$HOST" 'test -d ~/workspace/literature'; then
        echo "==> literature"
        tmp="$(mktemp -d)"
        trap 'rm -rf "$tmp"' EXIT
        unzip -qo "$REPO/LoopFormers.zip" -d "$tmp"
        src="$(find "$tmp" -type d -name LoopFormers -print -quit)"
        scp -qr "${SSH_OPTS[@]}" "${src:-$tmp}" "$HOST:workspace/literature"
    fi
fi

# Hosted `one-layer submit` needs an API key, and `one-layer login` wants an interactive browser
# callback the box does not have. Opt in explicitly — this copies a credential off your laptop.
if [[ "${SEND_CREDENTIALS:-0}" == 1 && -f "$HOME/.config/one-layer/config.json" ]]; then
    echo "==> one-layer credentials"
    ssh "${SSH_OPTS[@]}" "$HOST" 'mkdir -p ~/.config/one-layer && chmod 700 ~/.config/one-layer'
    scp -q "${SSH_OPTS[@]}" "$HOME/.config/one-layer/config.json" "$HOST:.config/one-layer/config.json"
    ssh "${SSH_OPTS[@]}" "$HOST" 'chmod 600 ~/.config/one-layer/config.json'
fi

# Keep the kit's own files out of `git status` so the mentor sees the researcher's work and only
# the researcher's work. The clone's HEAD is the baseline; anything else in status is the agent.
# human-ideas.md is excluded because the mentor writes it (its reveals are not the researcher's diff).
ssh "${SSH_OPTS[@]}" "$HOST" bash -s <<'REMOTE'
set -euo pipefail
cd ~/workspace
[ -d .git ] || exit 0
for path in CLAUDE.md human-ideas.md literature/ runs/; do
    grep -qxF "$path" .git/info/exclude 2>/dev/null || echo "$path" >> .git/info/exclude
done
REMOTE

echo
echo "deployed to $HOST"
echo "  researcher:  ssh $HOST -> cd ~/workspace && claude --dangerously-skip-permissions"
echo "  mentor:      second pane -> cd ~/monitor && claude --dangerously-skip-permissions"
