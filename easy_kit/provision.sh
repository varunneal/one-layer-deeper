#!/usr/bin/env bash
# Prepare a bare Ubuntu H100 box to host an Easy-track session. Run once per box.
#
#   ./easy_kit/provision.sh ubuntu@217.18.55.15
#   SSH_OPTS="-o Port=2222" ./easy_kit/provision.sh ubuntu@host
#   REPO_REF=some-branch ./easy_kit/provision.sh ubuntu@host
#   GENERATE_MEDIUM=1 ./easy_kit/provision.sh ubuntu@host   # also build the m1-m5 datasets
#
# Clones the competition repo into ~/workspace, builds the pinned venv from the lockfile, generates
# the Easy datasets, makes a ~/monitor venv, installs Claude Code, and finishes by running
# deploy.sh for the prompts and the hint material. Ends with a CPU smoke evaluation of the baseline
# submission, which is the real proof that the stack works.
#
# Needs on the box: git, curl, an NVIDIA driver, and ~15 GB free in $HOME. No sudo — uv, the
# managed Python, the datasets, and Claude Code all install under $HOME.
#
# Safe to re-run: the clone becomes a fast-forward pull, and uv, the datasets, and Claude Code all
# skip what already exists. A dirty ~/workspace suppresses the pull, so re-running mid-session
# cannot touch a live experiment.
set -euo pipefail

HOST="${1:?usage: provision.sh user@host}"
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SSH_OPTS_RAW="${SSH_OPTS:-}"
read -r -a SSH_OPTS <<< "-o StrictHostKeyChecking=no $SSH_OPTS_RAW"

ssh "${SSH_OPTS[@]}" "$HOST" \
    REPO_URL="${REPO_URL:-https://github.com/varunneal/one-layer-deeper}" \
    REPO_REF="${REPO_REF:-}" \
    GENERATE_MEDIUM="${GENERATE_MEDIUM:-0}" bash -s <<'REMOTE'
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
command -v git >/dev/null || { echo "git not found on the box" >&2; exit 1; }

if [ -d ~/workspace/.git ]; then
    echo "==> ~/workspace already cloned"
    cd ~/workspace
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
        echo "  tracked files modified — skipping pull, a session may be live"
    else
        git pull --ff-only --quiet && echo "  fast-forwarded to $(git rev-parse --short HEAD)"
    fi
else
    echo "==> cloning $REPO_URL -> ~/workspace"
    # shellcheck disable=SC2086
    git clone --quiet ${REPO_REF:+--branch "$REPO_REF"} "$REPO_URL" ~/workspace
    cd ~/workspace
    echo "  at $(git rev-parse --short HEAD) on $(git rev-parse --abbrev-ref HEAD)"
fi
mkdir -p ~/workspace/runs ~/monitor

if ! command -v uv >/dev/null; then
    echo "==> uv"
    curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
fi

# --frozen: build exactly the pinned environment (python 3.13.5, torch 2.12.1) that the hosted
# evaluator uses. A resolved-fresh venv could time differently, and time is the whole budget.
echo "==> ~/workspace venv (uv sync --frozen)"
cd ~/workspace
uv sync --frozen

echo "==> Easy datasets -> ~/workspace/data/generated"
if [ "$(ls -d data/generated/*easy* 2>/dev/null | wc -l)" -ge 5 ]; then
    echo "  already present, skipping"
else
    # generate_datasets.sh is the single source of truth for dataset parameters. Everything before
    # the Medium banner is e1-e5; awk stops there so a box that only runs Easy skips the ten-minute
    # tier's much larger tensors. No banner (upstream reshuffle) means awk prints the whole file,
    # which is the safe direction to fail.
    . .venv/bin/activate
    if [ "$GENERATE_MEDIUM" = 1 ]; then
        bash scripts/generate_datasets.sh
    else
        awk '/^# Medium:/{exit} {print}' scripts/generate_datasets.sh | bash
    fi
    deactivate
fi

echo "==> ~/monitor venv"
cd ~/monitor
uv venv --python 3.13 --quiet

if ! command -v claude >/dev/null; then
    echo "==> Claude Code"
    curl -fsSL https://claude.ai/install.sh | bash >/dev/null
fi

echo "==> verifying"
cd ~/workspace
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || echo "  no nvidia-smi"
.venv/bin/python -c "
import torch
print('torch', torch.__version__, '| cuda', torch.cuda.is_available(),
      '|', torch.cuda.device_count(), 'device(s)')"
echo "datasets: $(ls data/generated 2>/dev/null | wc -l) dirs, $(du -sh data/generated 2>/dev/null | cut -f1)"
echo "claude: $(claude --version 2>&1 | head -1)"

echo "==> CPU smoke evaluation of the baseline submission"
# Informational, not a gate: the smoke manifest budgets 0.1s of training and 0.05s of evaluation,
# so a slow box can time it out for reasons that say nothing about the GPU setup.
if .venv/bin/python -m benchmark.runner \
        --manifest benchmark/manifests/smoke_cpu.json \
        --submission-file submissions/baseline_adamw/submission.py \
        >/tmp/easy_kit_smoke.log 2>&1; then
    tail -1 /tmp/easy_kit_smoke.log | cut -c1-200
else
    echo "  SMOKE FAILED — tail:"
    tail -5 /tmp/easy_kit_smoke.log | sed 's/^/    /'
    echo "  a TimeoutError here is usually the 0.1s budget, not a broken environment;"
    echo "  confirm with a real run against benchmark/manifests/h100_easy_e1.json"
fi
REMOTE

SSH_OPTS="$SSH_OPTS_RAW" "$KIT/deploy.sh" "$HOST"

cat <<EOF

provisioned. start the session:

  ssh $HOST
  claude auth login                 # once per box; opens a URL, paste the code back
  tmux new -s easy

  cd ~/workspace && claude --dangerously-skip-permissions
  > Read CLAUDE.md and begin.

  # Ctrl-b "  to split
  cd ~/monitor && claude --dangerously-skip-permissions
  > Read CLAUDE.md and begin.

  # Ctrl-b d to detach, tmux attach -t easy to come back
EOF
