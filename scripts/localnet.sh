#!/usr/bin/env bash
# Start the official local Bittensor chain in Docker, reachable only from this machine.
#   scripts/localnet.sh                  fast blocks of 0.25 s: a 170-block round takes about 45 s
#   FAST_BLOCKS=0 scripts/localnet.sh    real 12 s blocks
#   LOCALNET_MEMORY=3g scripts/localnet.sh   cap the container's memory
#   scripts/localnet.sh stop             remove the container
# The image runs four validator nodes, which need more than 2 GB together.
set -euo pipefail

NAME="${LOCALNET_NAME:-winnow-localnet}"
IMAGE="ghcr.io/raofoundation/subtensor-localnet:${TAG:-devnet}"
LIMIT=()
[[ -n "${LOCALNET_MEMORY:-}" ]] && LIMIT=(--memory "$LOCALNET_MEMORY")
RPC="http://127.0.0.1:9944"

if [[ "${1:-}" == "stop" ]]; then
  docker rm -f "$NAME" >/dev/null
  echo "removed $NAME"
  exit 0
fi

FAST="True"
[[ "${FAST_BLOCKS:-1}" == "0" ]] && FAST="False"
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" "${LIMIT[@]}" \
  -p 127.0.0.1:9944:9944 -p 127.0.0.1:9945:9945 "$IMAGE" "$FAST" >/dev/null
echo "waiting for $NAME on ws://127.0.0.1:9944 (fast blocks: $FAST)"
for _ in $(seq 1 60); do
  header=$(curl -s -H "Content-Type: application/json" \
    -d '{"id":1,"jsonrpc":"2.0","method":"chain_getHeader","params":[]}' "$RPC" || true)
  if [[ "$header" == *'"number"'* ]]; then
    echo "the chain is up"
    exit 0
  fi
  sleep 2
done
echo "the chain did not start; see: docker logs $NAME" >&2
exit 1
