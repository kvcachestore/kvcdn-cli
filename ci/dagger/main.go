package main

import (
	"context"
	"fmt"

	"dagger/kvcdn/internal/dagger"
)

const rustImage = "rust:1.95-bookworm"

type Kvcdn struct{}

// rustBuilder returns a Rust container with the source and cargo caches mounted.
func rustBuilder(src *dagger.Directory) *dagger.Container {
	cargoRegistry := dag.CacheVolume("kvcdn-cargo-registry")
	cargoGit := dag.CacheVolume("kvcdn-cargo-git")
	targetCache := dag.CacheVolume("kvcdn-cargo-target")

	return dag.Container().
		From(rustImage).
		WithMountedDirectory("/src", src).
		WithWorkdir("/src").
		WithMountedCache("/usr/local/cargo/registry", cargoRegistry).
		WithMountedCache("/usr/local/cargo/git", cargoGit).
		WithMountedCache("/src/target", targetCache)
}

// Build compiles the kvcdn release binary, strips it, and returns the directory
// containing the packaged artifact.
func (m *Kvcdn) Build(ctx context.Context, src *dagger.Directory) (*dagger.Directory, error) {
	builder := rustBuilder(src).
		WithExec([]string{"cargo", "build", "--release", "--locked"}).
		WithExec([]string{"cp", "/src/target/release/kvcdn", "/tmp/kvcdn"}).
		WithExec([]string{"strip", "/tmp/kvcdn"}).
		WithExec([]string{"sh", "-c", "mkdir -p /out && cp /tmp/kvcdn /out/kvcdn-x86_64-unknown-linux-gnu && tar -czf /out/kvcdn-x86_64-unknown-linux-gnu.tar.gz -C /out kvcdn-x86_64-unknown-linux-gnu"})

	return builder.Directory("/out"), nil
}

// Pr runs cargo fmt --check, cargo clippy, and cargo test to gate merges.
func (m *Kvcdn) Pr(ctx context.Context, src *dagger.Directory) error {
	_, err := rustBuilder(src).
		WithExec([]string{"rustup", "component", "add", "rustfmt", "clippy"}).
		WithExec([]string{"cargo", "fmt", "--check"}).
		WithExec([]string{"cargo", "clippy", "--all-targets", "--", "-D", "warnings"}).
		WithExec([]string{"cargo", "test"}).
		Sync(ctx)
	return err
}

// Release runs PR checks and builds the release binary, returning the directory
// containing the packaged artifact.
func (m *Kvcdn) Release(ctx context.Context, src *dagger.Directory) (*dagger.Directory, error) {
	if err := m.Pr(ctx, src); err != nil {
		return nil, fmt.Errorf("pr checks: %w", err)
	}

	return m.Build(ctx, src)
}

// DeployBackend builds the backend Docker image and deploys it to Fly.io.
// It expects a FLY_API_TOKEN secret to be available in the Dagger environment.
func (m *Kvcdn) DeployBackend(ctx context.Context, src *dagger.Directory, flyApiToken *dagger.Secret) (*dagger.Container, error) {
	backend := src.Directory("backend")

	flyInstaller := dag.Container().
		From("alpine/curl").
		WithExec([]string{"sh", "-c", "curl -L https://fly.io/install.sh | sh"})

	deployer := dag.Container().
		From("node:22-alpine").
		WithDirectory("/backend", backend).
		WithWorkdir("/backend").
		WithFile("/usr/local/bin/flyctl", flyInstaller.File("/root/.fly/bin/flyctl")).
		WithSecretVariable("FLY_API_TOKEN", flyApiToken).
		WithExec([]string{"sh", "-c", "flyctl deploy --app kvcachestore --dockerfile Dockerfile"})

	return deployer.Sync(ctx)
}

// FlyCommand runs an arbitrary flyctl command in a container with the deploy token.
// Useful for checking status, reading logs, or inspecting secrets when the local
// CLI token is not available.
func (m *Kvcdn) FlyCommand(ctx context.Context, flyApiToken *dagger.Secret, args []string) (string, error) {
	flyInstaller := dag.Container().
		From("alpine/curl").
		WithExec([]string{"sh", "-c", "curl -L https://fly.io/install.sh | sh"})

	cmd := append([]string{"flyctl"}, args...)
	out, err := dag.Container().
		From("alpine:latest").
		WithFile("/usr/local/bin/flyctl", flyInstaller.File("/root/.fly/bin/flyctl")).
		WithSecretVariable("FLY_API_TOKEN", flyApiToken).
		WithExec(cmd).
		Stdout(ctx)
	return out, err
}
