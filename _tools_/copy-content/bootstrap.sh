#!/bin/sh
set -eu

mkdir -p "/host-output/"

cp -pR /payload/. "/host-output/"

# The default mode is one-shot: copy the payload and exit successfully.
# Podman auto-update needs a running container, so opt in with
# KEEP_RUNNING=true when this image is managed by a systemd Quadlet unit.
case "${KEEP_RUNNING:-false}" in
  1|true|TRUE|yes|YES)
    sleep 2147483647 &
    sleeper_pid=$!
    trap 'kill -TERM "$sleeper_pid" 2>/dev/null || true; wait "$sleeper_pid" || true; exit 0' INT TERM
    wait "$sleeper_pid"
    ;;
  0|false|FALSE|no|NO|'')
    ;;
  *)
    echo "Invalid KEEP_RUNNING value: ${KEEP_RUNNING}" >&2
    exit 2
    ;;
esac