#!/usr/bin/env bash
# Run tests or agent evaluations in a locked-down container.
#
#   scripts/sandbox.sh                      backend tests, then the offline evaluation
#   scripts/sandbox.sh test [pytest args]   backend tests
#   scripts/sandbox.sh eval [args]          offline evaluation (python -m Eval.agent run ...)
#   scripts/sandbox.sh eval-live [args]     real model: network on, one API key passed in, costs money
#   scripts/sandbox.sh exec CMD [args]      any other command, offline
#
# For eval-live, load the key from .env; only the names in LIVE_ENV reach the container:
#   uv run --no-project --env-file .env scripts/sandbox.sh eval-live --engine langgraph --k 5 --yes
#
# SANDBOX_IMAGE=name skips the build and uses that image.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${SANDBOX_IMAGE:-fingent-sandbox:local}"
OUT="$ROOT/Eval/runs/agent"
LIVE_ENV=(QIANWEN_API_KEY MODEL_BASE_URL MODEL_NAME MODEL_TEMPERATURE FINGENT_AGENTIC_THINKING)

run() {
  local mode="$1" network="$2"
  shift 2
  local commit uid gid
  commit="$(git -C "$ROOT" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)"
  [ -z "$(git -C "$ROOT" status --porcelain 2>/dev/null)" ] || commit="$commit-dirty"
  # The caller's id, so that reports are writable; never root.
  uid="$(id -u)" gid="$(id -g)"
  [ "$uid" != 0 ] || { uid=65532 gid=65532; }
  local env=(--env "FINGENT_SANDBOX=$mode" --env "FINGENT_EVAL_COMMIT=$commit" --env CI)
  if [ "$mode" = live ]; then
    local name
    for name in "${LIVE_ENV[@]}"; do
      [ -z "${!name:-}" ] || env+=(--env "$name") # by name: the value stays off the command line
    done
  fi
  mkdir -p "$OUT"
  docker run --rm --init \
    --network "$network" \
    --read-only --tmpfs /tmp:rw,nosuid,nodev,size=1g,mode=1777 \
    --cap-drop ALL --security-opt no-new-privileges \
    --user "$uid:$gid" --pids-limit 512 --memory "${SANDBOX_MEMORY:-1800m}" \
    --mount "type=bind,src=$OUT,dst=/out" \
    "${env[@]}" "$IMAGE" "$@"
}

tests() { run offline none python -m pytest -q -p no:cacheprovider "$@"; }
evaluate() { run offline none python -m Eval.agent run --out /out "$@"; }

[ -n "${SANDBOX_IMAGE:-}" ] ||
  docker build --quiet --file "$ROOT/docker/sandbox.Dockerfile" --tag "$IMAGE" "$ROOT" >/dev/null

command="${1:-all}"
[ $# -eq 0 ] || shift
case "$command" in
  all) tests && evaluate ;;
  test) tests "$@" ;;
  eval) evaluate "$@" ;;
  eval-live) run live bridge python -m Eval.agent run --layer live --out /out "$@" ;;
  exec) run offline none "$@" ;;
  *) sed -n '2,15p' "${BASH_SOURCE[0]}" >&2; exit 2 ;;
esac
