#!/bin/sh
# A local chat: a system prompt, and reasoning turned on for the models whose
# template has a block.
#
#   examples/chat.sh [models/x.pnf] [think budget, default 512]   # or set PINFER_MODEL
#
# To make any of it permanent, put the words in PINFER_OPTS instead - a shell
# profile, a systemd unit - and every pinfer command on the box picks them up,
# while the command line still wins:
#
#   export PINFER_OPTS="-c 2048 --think --think-budget 512"
set -e
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODEL=${1:-$PINFER_MODEL}
BUDGET=${2:-512}
[ -n "$MODEL" ] || { echo "usage: examples/chat.sh <model.pnf>"; exit 1; }

SYSTEM="You are a terse assistant running on a small board. Three sentences at most."

# The templates that have a reasoning block. The others ignore --think, but
# asking for a budget they cannot spend reads like a bug, so only pass it here.
THINK=
if "$ROOT/pinfer" info "$MODEL" 2>/dev/null \
   | grep -Eq 'template .*(think|qwen35|granite42|smollm3)'; then
    THINK="--think --think-budget $BUDGET"
fi

exec "$ROOT/pinfer" "$MODEL" --system "$SYSTEM" $THINK
