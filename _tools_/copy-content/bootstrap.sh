#!/bin/sh
set -eu

mkdir -p "/host-output/"

cp -pR /payload/. "/host-output/"

# Keep the container running. This lets Podman auto-update restart it when a
# newer image is available, which runs this copy step again.
exec "$@"
