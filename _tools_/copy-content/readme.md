# Container payload seeder

This small BusyBox-based container copies a directory embedded in its image to a directory on the host, then stays running.

It is useful for delivering configuration templates, scripts, certificates, static assets, or any other versioned payload together with a container image. The container never receives unrestricted access to the host: it can write only to the directory explicitly bind-mounted at `/host-output`.

Remaining running is intentional. Podman's registry auto-update mechanism operates on running, systemd-managed containers. When it detects a new image, it pulls it and restarts the service; the restart runs the copy step again and deploys the payload from the new image.

## How it works

The image contains the payload at `/payload`. When the container starts, `bootstrap.sh` creates `/host-output`, copies the payload, and finally executes the default `sleep` command:

```sh
cp -pR /payload/. /host-output/
exec "$@"
```

The trailing `/.` is intentional: it copies the *contents* of `payload`, rather than creating an extra `payload` directory in the destination.

`cp -pR` recursively copies the files and attempts to preserve timestamps, modes (including the executable bit), and ownership. Preserving ownership may not be possible with rootless Podman or when the container lacks permission to `chown` the mounted directory; in that case the files keep the ownership allowed by the host user-namespace mapping.

Existing files with the same name are overwritten. Files removed from a newer image are **not** deleted from the host destination. This is deliberate: the host directory may contain locally created files. Use a separate, explicit cleanup policy if an exact mirror is required.

## Build

Place the files to distribute under `payload/` next to `Containerfile` and `bootstrap.sh`:

```text
.
├── Containerfile
├── bootstrap.sh
└── payload/
    ├── config.yaml
    └── bin/
        └── helper
```

Build and tag the image:

```bash
podman build -t quay.io/example/config-seeder:1.0.0 -f Containerfile .
```

Publish it when it is ready:

```bash
podman push quay.io/example/config-seeder:1.0.0
```

## Test with `podman run`

Create a disposable host directory and run the seeder:

```bash
mkdir -p /tmp/config-seeder-test

podman run --rm \
  --name config-seeder-test \
  -v /tmp/config-seeder-test:/host-output:Z \
  -d \
  quay.io/example/config-seeder:1.0.0
```

On SELinux-enabled hosts such as RHEL or Fedora, `:Z` gives the mount a private container label. Use `:z` only when the same host directory must be shared by multiple containers.

Inspect the copied files, permissions, and ownership:

```bash
find /tmp/config-seeder-test -printf '%M %u:%g %p\n'
```

The container keeps running after the copy is done (see "Why" in next section). If you want, you can stop the container when finished running:

```bash
podman stop config-seeder-test
```

To deploy to another location, change only the host side of the bind mount:

```bash
podman run --rm \
  -d \
  -v /etc/my-application:/host-output:Z \
  quay.io/example/config-seeder:1.0.0
```

## Automatic updates with Quadlet

The supplied `Containerfile` and `bootstrap.sh` already keep the container alive after the copy. This is required for `AutoUpdate=registry`: Podman checks running systemd-managed containers, pulls a changed image digest, and restarts their service. Restarting the service starts a new container from the new image and copies its `/payload` content to the host again.

Create `/etc/containers/systemd/config-seeder.container`:

```ini
[Unit]
Description=Copy the config-seeder image payload to the host

[Container]
Image=quay.io/example/config-seeder:latest
Volume=/datos/contenedores/volumenes/my-application/config:/host-output:Z
AutoUpdate=registry

[Service]
Restart=always

[Install]
WantedBy=multi-user.target
```

Use a fully qualified image reference, such as `quay.io/example/config-seeder:latest`, for `AutoUpdate=registry`. Replace the left side of `Volume=` with the desired host destination; `/host-output` stays fixed inside the container.

Enable the service and the Podman update timer:

```bash
install -d -m 0750 /datos/contenedores/volumenes/my-application/config

systemctl daemon-reload
systemctl enable --now config-seeder.service
systemctl enable --now podman-auto-update.timer
```

When the timer finds a new image digest, Podman pulls the image and restarts `config-seeder.service`. The new container runs `bootstrap.sh` again, copying the updated payload to the host before going back to sleep.

To check for updates immediately instead of waiting for the timer:

```bash
systemctl start podman-auto-update.service
```

To update manually without using the timer:

```bash
podman pull quay.io/example/config-seeder:latest
systemctl restart config-seeder.service
```

## Security considerations

- Mount only the exact directory the seeder needs to populate; do not mount `/`, `/etc`, or a broad data directory.
- Keep image tags immutable in production where possible (for example, a release tag or digest). A mutable `latest` tag is convenient for automated delivery but should be governed by your image-promotion process.
- Run rootful or rootless Podman consistently with the service that will consume the files, particularly when ownership matters.
- Review payload changes as you would any other code or configuration change: an image update writes those files to the mounted host directory.
