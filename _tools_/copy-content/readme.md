# Container payload seeder

This small BusyBox-based container copies a directory embedded in its image to a directory on the host.

It is useful for delivering configuration templates, scripts, certificates, static assets, or any other versioned payload together with a container image. The container never receives unrestricted access to the host: it can write only to the directory explicitly bind-mounted at `/host-output`.

By default this is a one-shot container: it copies the payload and exits successfully. Set `KEEP_RUNNING=true` when it is managed by a Quadlet unit with registry auto-updates. In that mode it stays alive after copying, allowing Podman to detect an updated image, restart the service, and run the copy step again.

## How it works

The image contains the payload at `/payload`. When the container starts, `bootstrap.sh` creates `/host-output` and copies the payload:

```sh
cp -pR /payload/. /host-output/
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

## One-shot usage with `podman run`

Create a disposable host directory and run the seeder:

```bash
mkdir -p /tmp/config-seeder-test

podman run --rm \
  --name config-seeder-test \
  -v /tmp/config-seeder-test:/host-output:Z \
  quay.io/example/config-seeder:1.0.0
```

On SELinux-enabled hosts such as RHEL or Fedora, `:Z` gives the mount a private container label. Use `:z` only when the same host directory must be shared by multiple containers.

Inspect the copied files, permissions, and ownership:

```bash
find /tmp/config-seeder-test -printf '%M %u:%g %p\n'
```

To deploy to another location, change only the host side of the bind mount:

```bash
podman run --rm \
  -v /etc/my-application:/host-output:Z \
  quay.io/example/config-seeder:1.0.0
```

## Automatic updates with Quadlet

`podman auto-update` checks running systemd-managed containers. A one-shot seeder has already exited, so it cannot be selected for an automatic registry update. The Quadlet unit therefore enables persistent mode with `KEEP_RUNNING=true`.

In persistent mode, the script runs `sleep` as a child and handles `SIGINT` and `SIGTERM` itself. This is important because a bare `sleep` used as container PID 1 can ignore those termination signals. The script stops the child and exits cleanly when systemd stops or restarts the service.

Create `/etc/containers/systemd/config-seeder.container`:

```ini
[Unit]
Description=Copy the config-seeder image payload to the host

[Container]
Image=quay.io/example/config-seeder:latest
Volume=/var/lib/my-application/config:/host-output:Z
Environment=KEEP_RUNNING=true
AutoUpdate=registry

[Service]
ExecStartPre=/usr/bin/mkdir -p /var/lib/my-application/config

Restart=always

[Install]
WantedBy=multi-user.target
```

Use a fully qualified image reference, such as `quay.io/example/config-seeder:latest`, for `AutoUpdate=registry`. Replace the left side of `Volume=` with the desired host destination; `/host-output` stays fixed inside the container.

Enable the service and the Podman update timer:

```bash
install -d -m 0750 /var/lib/my-application/config

systemctl daemon-reload
systemctl enable --now config-seeder.service
systemctl enable --now podman-auto-update.timer
```

When the timer finds a new image digest, Podman pulls the image and restarts `config-seeder.service`. The new container runs `bootstrap.sh` again, copies the updated payload to the host, and remains running until the next restart or stop.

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
