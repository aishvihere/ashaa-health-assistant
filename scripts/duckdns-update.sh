#!/usr/bin/env bash
# Tell DuckDNS the server's CURRENT public IP, so the free name (e.g. ashaa-health-assistant.duckdns.org) follows the instance.
#
# Why: without an Elastic IP, an EC2 instance gets a NEW public IPv4 address every time it is stopped and started.
# Run this at boot and the DNS name is repointed within seconds, with no manual step.
#
# One-time setup on the server (as root; the token never goes in git, the repo .env or a container):
#
#   sudo tee /etc/duckdns.env >/dev/null <<'EOF'
#   DUCKDNS_TOKEN=paste-the-token-from-duckdns.org
#   EOF
#   sudo chmod 600 /etc/duckdns.env
#
#   sudo cp scripts/duckdns-update.sh /usr/local/bin/duckdns-update.sh
#   sudo chmod 755 /usr/local/bin/duckdns-update.sh
#   ( sudo crontab -l 2>/dev/null; echo '@reboot /usr/local/bin/duckdns-update.sh' ) | sudo crontab -
#
# Test it by hand:  sudo /usr/local/bin/duckdns-update.sh   (prints "duckdns: updated ...")
# Log lines go to syslog under the tag "duckdns":  journalctl -t duckdns --no-pager | tail
#
# The subdomain defaults to ashaa-health-assistant (=> ashaa-health-assistant.duckdns.org). To use another, add
# DUCKDNS_DOMAIN=<subdomain only, no ".duckdns.org"> to /etc/duckdns.env. Leaving ip= empty makes DuckDNS use the address the
# request came from, which on EC2 is the instance's own public IP.

set -euo pipefail

ENV_FILE="${DUCKDNS_ENV_FILE:-/etc/duckdns.env}"
ATTEMPTS="${DUCKDNS_ATTEMPTS:-10}"   # the network can be a few seconds late at boot
WAIT_SECONDS="${DUCKDNS_WAIT:-6}"

log() { logger -t duckdns -- "$*" 2>/dev/null || true; echo "duckdns: $*"; }

if [[ ! -r "$ENV_FILE" ]]; then
  log "cannot read $ENV_FILE - nothing updated"
  exit 1
fi
# shellcheck disable=SC1090
source "$ENV_FILE"

# This project's name; set DUCKDNS_DOMAIN in the env file only if you ever use a different one.
DUCKDNS_DOMAIN="${DUCKDNS_DOMAIN:-ashaa-health-assistant}"

if [[ -z "${DUCKDNS_TOKEN:-}" ]]; then
  log "DUCKDNS_TOKEN must be set in $ENV_FILE"
  exit 1
fi

for ((i = 1; i <= ATTEMPTS; i++)); do
  # The URL (which contains the token) is fed to curl on stdin, so it never shows up in `ps` output or in logs.
  response="$(printf 'url = "https://www.duckdns.org/update?domains=%s&token=%s&ip="\n' \
      "$DUCKDNS_DOMAIN" "$DUCKDNS_TOKEN" | curl -sS --max-time 15 -K - 2>/dev/null || true)"
  if [[ "$response" == "OK" ]]; then
    log "updated ${DUCKDNS_DOMAIN}.duckdns.org (attempt $i)"
    exit 0
  fi
  log "attempt $i/$ATTEMPTS did not succeed (response: ${response:-none}); retrying in ${WAIT_SECONDS}s"
  sleep "$WAIT_SECONDS"
done

log "gave up after $ATTEMPTS attempts - ${DUCKDNS_DOMAIN}.duckdns.org still points at the old IP"
exit 1
