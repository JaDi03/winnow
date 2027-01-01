#!/usr/bin/env bash
# Run Winnow's neurons with the settings of an env file (see .env.example).
#   scripts/run.sh ENV_FILE miners        start the five reference miners in the background
#   scripts/run.sh ENV_FILE miner NAME    run one reference miner in the foreground (systemd)
#   scripts/run.sh ENV_FILE coordinator   run the validator that builds the rounds
#   scripts/run.sh ENV_FILE independent   run a validator that checks the coordinator's rounds
#   scripts/run.sh ENV_FILE stop          stop the miners this script started
# Logs, state and round files go to .state/.
set -euo pipefail
cd "$(dirname "$0")/.."

USAGE="usage: scripts/run.sh ENV_FILE miners|miner NAME|coordinator|independent|stop"
ENV_FILE="${1:?$USAGE}"
ROLE="${2:?$USAGE}"
set -a
# shellcheck source=/dev/null
source "$ENV_FILE"
set +a
: "${NETUID:?set NETUID in $ENV_FILE}"
export EXTERNAL_IP="${EXTERNAL_IP:-auto}"
# behind the proxy in deploy/nginx, a neuron listens on its public port plus this offset
OFFSET="${LISTEN_PORT_OFFSET:-0}"

PROFILES=(skilled baseline cheater poisoner invalid)
PY="${UV_PROJECT_ENVIRONMENT:-.venv}/bin/python"
port_of() {  # the public port of a miner profile: 8091 to 8095
  local i
  for i in "${!PROFILES[@]}"; do
    if [[ "${PROFILES[$i]}" == "$1" ]]; then
      echo $((8091 + i))
      return
    fi
  done
  echo "unknown miner: ${1:-none} (one of ${PROFILES[*]})" >&2
  return 1
}
mkdir -p .state/logs .state/run .state/miners
if [[ "$ROLE" == "miner" ]]; then
  PROFILE="${3:-}"
  MINER_PORT="$(port_of "$PROFILE")"
fi
if [[ "$ROLE" == "miners" ]]; then
  # new miners could not take the ports, and stop would no longer reach the old ones
  for pid_file in .state/run/miner-*.pid; do
    if [[ -e "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
      echo "the miners are already running; stop them first: scripts/run.sh $ENV_FILE stop" >&2
      exit 1
    fi
  done
fi
[[ "$ROLE" == "stop" ]] || uv sync --locked --extra subnet -q

case "$ROLE" in
  miners)
    : "${MINER_WALLET:?set MINER_WALLET in $ENV_FILE}"
    for i in "${!PROFILES[@]}"; do
      profile="${PROFILES[$i]}"
      port=$((8091 + i))
      BT_WALLET="$MINER_WALLET" BT_WALLET_HOTKEY="$profile" MINER_PROFILE="$profile" \
        PORT="$((port + OFFSET))" EXTERNAL_PORT="$port" \
        MINER_RECIPES_PATH=".state/miners/$profile-recipes.json" \
        nohup "$PY" -m winnow.subnet.miner >".state/logs/miner-$profile.log" 2>&1 &
      echo $! >".state/run/miner-$profile.pid"
      echo "$profile on port $port, log .state/logs/miner-$profile.log"
    done
    ;;
  miner)
    : "${MINER_WALLET:?set MINER_WALLET in $ENV_FILE}"
    BT_WALLET="$MINER_WALLET" BT_WALLET_HOTKEY="$PROFILE" MINER_PROFILE="$PROFILE" \
      PORT="$((MINER_PORT + OFFSET))" EXTERNAL_PORT="$MINER_PORT" \
      MINER_RECIPES_PATH=".state/miners/$PROFILE-recipes.json" \
      exec "$PY" -m winnow.subnet.miner
    ;;
  coordinator)
    : "${OWNER_WALLET:?set OWNER_WALLET in $ENV_FILE}"
    : "${OWNER_HOTKEY:?set OWNER_HOTKEY in $ENV_FILE}"
    COORDINATOR_PORT="${COORDINATOR_PORT:-8090}"
    BT_WALLET="$OWNER_WALLET" BT_WALLET_HOTKEY="$OWNER_HOTKEY" WINNOW_ROLE=coordinator \
      PORT="$((COORDINATOR_PORT + OFFSET))" EXTERNAL_PORT="$COORDINATOR_PORT" \
      STATE_PATH=.state/coordinator.json \
      ROUNDS_DIR=.state/rounds exec "$PY" -m winnow.subnet.validator
    ;;
  independent)
    : "${INDEPENDENT_WALLET:?set INDEPENDENT_WALLET in $ENV_FILE}"
    : "${INDEPENDENT_HOTKEY:?set INDEPENDENT_HOTKEY in $ENV_FILE}"
    BT_WALLET="$INDEPENDENT_WALLET" BT_WALLET_HOTKEY="$INDEPENDENT_HOTKEY" \
      WINNOW_ROLE=independent STATE_PATH=.state/independent.json \
      exec "$PY" -m winnow.subnet.validator
    ;;
  stop)
    for pid_file in .state/run/miner-*.pid; do
      [[ -e "$pid_file" ]] || continue
      kill "$(cat "$pid_file")" 2>/dev/null || true
      rm -f "$pid_file"
    done
    echo "stopped the miners"
    ;;
  *)
    echo "$USAGE" >&2
    exit 1
    ;;
esac
