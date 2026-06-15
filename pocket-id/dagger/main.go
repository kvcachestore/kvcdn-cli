package main

import (
	"context"

	"dagger/pocket-id/internal/dagger"
)

type PocketId struct{}

// flyInstaller returns a container with the flyctl binary installed.
func flyInstaller() *dagger.Container {
	return dag.Container().
		From("alpine/curl").
		WithExec([]string{"sh", "-c", "curl -L https://fly.io/install.sh | sh"})
}

// deployApp deploys a Fly.io app from a fly.toml directory.
func deployApp(ctx context.Context, name string, src *dagger.Directory, token *dagger.Secret) (*dagger.Container, error) {
	return dag.Container().
		From("node:22-alpine").
		WithDirectory("/app", src).
		WithWorkdir("/app").
		WithFile("/usr/local/bin/flyctl", flyInstaller().File("/root/.fly/bin/flyctl")).
		WithSecretVariable("FLY_API_TOKEN", token).
		WithExec([]string{"sh", "-c", "flyctl deploy --app " + name}).
		Sync(ctx)
}

// DeployPocketId deploys the Pocket ID app to Fly.io.
// It expects a FLY_API_TOKEN secret to be available in the Dagger environment.
func (m *PocketId) DeployPocketId(ctx context.Context, src *dagger.Directory, flyApiToken *dagger.Secret) (*dagger.Container, error) {
	return deployApp(ctx, "kvcachestore-pocket-id", src.Directory("pocket-id"), flyApiToken)
}

// DeployTunnel deploys the Cloudflare tunnel sidecar to Fly.io.
// It expects a FLY_API_TOKEN secret to be available in the Dagger environment.
func (m *PocketId) DeployTunnel(ctx context.Context, src *dagger.Directory, flyApiToken *dagger.Secret) (*dagger.Container, error) {
	return deployApp(ctx, "kvcachestore-pocket-id-cloudflared", src.Directory("pocket-id/cloudflared"), flyApiToken)
}

// DeployAll deploys both the Pocket ID app and its Cloudflare tunnel sidecar.
// It expects a FLY_API_TOKEN secret to be available in the Dagger environment.
func (m *PocketId) DeployAll(ctx context.Context, src *dagger.Directory, flyApiToken *dagger.Secret) error {
	if _, err := m.DeployPocketId(ctx, src, flyApiToken); err != nil {
		return err
	}
	_, err := m.DeployTunnel(ctx, src, flyApiToken)
	return err
}
