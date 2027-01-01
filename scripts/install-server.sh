#!/usr/bin/env bash
# Run Winnow's neurons 24/7 on Ubuntu 24.04: systemd services behind the nginx proxy in deploy/.
# Run it from the clone, as the user that owns the wallets, once .env is filled in and the pool
# is built (docs/run-the-subnet.md, section 4). It asks for sudo. Run it again after git pull:
# it writes the services and the proxy again and restarts the neurons.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$(pwd)"

fail() {
  echo "$1" >&2
  exit 1
}
[[ "$(id -u)" -ne 0 ]] || fail "run it as the user that owns the wallets, not as root"
[[ "$REPO" != *[[:space:]]* ]] || fail "move the clone to a folder without spaces: $REPO"
[[ -f .env ]] || fail "copy .env.example to .env and fill it in first"
UV="$(command -v uv)" || fail "install uv first: https://docs.astral.sh/uv/getting-started/installation/"

read -r HOST_SET OFFSET_SET PORT_SET POOL_SET INDEPENDENT_SET EXTERNAL_SET < <(
  set -a
  # shellcheck source=/dev/null
  source .env
  echo "${HOST:--} ${LISTEN_PORT_OFFSET:-0} ${COORDINATOR_PORT:-8090} ${POOL_DIR:-data/sn13}" \
    "${INDEPENDENT_WALLET:--} ${EXTERNAL_IP:--}"
)
IPV4='^[0-9]{1,3}(\.[0-9]{1,3}){3}$'
[[ "$EXTERNAL_SET" =~ $IPV4 ]] ||
  fail "set EXTERNAL_IP in .env to this server's public IPv4 address: validators reach the neurons there"
# deploy/nginx/winnow.conf takes ports 8090 to 8095 and forwards to each one plus 10000
[[ "$HOST_SET" == "127.0.0.1" && "$OFFSET_SET" == "10000" ]] ||
  fail "set HOST=127.0.0.1 and LISTEN_PORT_OFFSET=10000 in .env: the proxy listens in front"
[[ "$PORT_SET" == "8090" ]] || fail "the proxy serves the coordinator on 8090: set COORDINATOR_PORT=8090"
[[ -f "$POOL_SET/manifest.json" ]] ||
  fail "build the pool first: uv run --locked --extra subnet python -m winnow.subnet.sn13 $POOL_SET"

sudo apt-get update -q
sudo apt-get install -y -q nginx nftables
"$UV" sync --locked --extra subnet

PATH_LINE="$(dirname "$UV"):/usr/local/bin:/usr/bin:/bin"
for unit in deploy/systemd/*; do
  sed -e "s|@REPO@|$REPO|g" -e "s|@USER@|$(id -un)|g" -e "s|@PATH@|$PATH_LINE|g" "$unit" |
    sudo tee "/etc/systemd/system/$(basename "$unit")" >/dev/null
done
sudo systemctl daemon-reload
# the server's own addresses, which the caps in nginx and nftables leave out
mapfile -t SELF < <({ echo 127.0.0.1; echo "$EXTERNAL_SET"; hostname -I | tr ' ' '\n'; } |
  grep -E "$IPV4" | sort -u)
printf '%s 1;\n' "${SELF[@]}" | sudo tee /etc/nginx/winnow-self.map >/dev/null
sudo install -d -m 755 /etc/winnow
(IFS=,; echo "define WINNOW_SELF = { ${SELF[*]} }") | sudo tee /etc/winnow/self.nft >/dev/null
# the per-address connection cap goes in before nginx takes the ports
sudo install -m 644 deploy/nftables/winnow.nft /etc/winnow/winnow.nft
sudo nft -c -f /etc/winnow/winnow.nft
sudo systemctl enable winnow-firewall.service
sudo systemctl restart winnow-firewall.service
sudo install -m 644 deploy/nginx/winnow.conf /etc/nginx/conf.d/winnow.conf
sudo nginx -t
sudo systemctl enable nginx
sudo systemctl reload-or-restart nginx

sudo systemctl enable winnow.target
if [[ "$INDEPENDENT_SET" != "-" ]]; then
  sudo systemctl add-wants winnow.target winnow-independent.service
fi
sudo systemctl restart winnow.target
echo "started; follow the logs with: journalctl -f -u 'winnow-*'"
