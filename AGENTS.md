# Agent Notes

## Repo layout

- `src/` — Rust CLI (`kvcdn`). Entry point `src/main.rs`.
- `backend/` — TypeScript/Fastify API. Entry point `backend/src/index.ts`.
- `ci/dagger/` — Dagger module for Rust release builds and Fly backend deploys.
- `pocket-id/` — Dagger module + Dockerfile for the private Pocket ID instance.
- `deploy/local/` — kind + MinIO local stack.
- `scripts/` — `build-release.sh` and `e2e-local.sh`.

## Daily commands

Rust CLI:

```bash
cargo test --workspace
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo build --release  # binary at target/release/kvcdn
```

Backend:

```bash
cd backend
npm test          # NODE_OPTIONS='--experimental-vm-modules' jest
npm run build     # tsc -> dist/
npm run dev       # tsx src/index.ts
```

## Release / deploy

Release binary:

```bash
./scripts/build-release.sh   # uses Dagger, exports dist/kvcdn-x86_64-unknown-linux-gnu.tar.gz
```

Backend to Fly.io:

```bash
# .env must contain FLY_API_TOKEN
set -a; source .env; set +a
dagger call -m ci/dagger deploy-backend --src=. --fly-api-token=env:FLY_API_TOKEN
```

Pocket ID to Fly.io:

```bash
set -a; source .env; set +a
dagger call -m pocket-id/dagger deploy-all --src=. --fly-api-token=env:FLY_API_TOKEN
```

The custom `pocket-id/Dockerfile` layers an entrypoint on the upstream image to seed the live SQLite `app_config.smtpFrom` value on every start.

## Tool paths

- `flyctl` is installed at `/home/a/.fly/bin/flyctl`, not on the default `PATH`.
- `dagger` is at `/home/a/.local/bin/dagger`.
- Load `.env` before passing `env:FLY_API_TOKEN` to Dagger; the variable is not exported by default.

## Local end-to-end stack

```bash
./scripts/e2e-local.sh
```

Requires: `kind`, `kubectl`, `docker`, `helm`, `cargo`, `curl`, `jq`, `xmllint`. It builds CLI + backend images, spins up kind with a registry on `localhost:5001`, deploys MinIO and the kvcdn API, then runs a login + upload flow against the mock OIDC provider.

## Things that are easy to miss

- The CLI and the backend must agree on `KVCDN_CLIENT_ID` / `client_id`. Default is `kvcdn-cli`. Backend `auth.ts` rejects tokens whose `aud` does not match.
- CLI auth now prefers OIDC device-code flow when the issuer advertises it, falling back to a local callback authorization-code flow. No redirect URI registration is required for device-code clients.
- Backend tests mock the OIDC provider via `KVCDN_MOCK_OIDC=true`; they do not need a live Pocket ID.
- The backend also enters mock mode automatically when `KVCDN_ISSUER_URL` is unset, but `KVCDN_MOCK_OIDC=true` makes the mock path explicit.
- The Pocket ID SQLite database lives on the Fly volume at `/app/backend/data/kvcachestore-pocket-id.db`. Seeding config in the image only works if the entrypoint writes to that mounted live DB on startup.
- `.env` is tracked locally and contains secrets. Do not commit it.
- Backend S3 setup: `forcePathStyle: true`, default `region: "us-east-1"`. Local stack needs `KVCDN_S3_FORCE_PATH_STYLE=true` and `KVCDN_S3_ENDPOINT` pointed at MinIO.
- The local stack uses bucket `artifacts`, credentials `minioadmin/minioadmin`, and path-style URLs (`KVCDN_S3_FORCE_PATH_STYLE=true` in `deploy/local/backend/configmap.yaml`).
- Backend artifact S3 layout: `artifacts/customers/{customer_id}/orgs/{org}/projects/{project}/{artifact_id}/` with `.meta.json` metadata sidecar.
- `backend/tsconfig.json` excludes `src/**/*.test.ts`; `jest.config.js` uses `ts-jest` with `useESM: true` and maps `.js` imports back to `.ts` files. Do not run `jest` without `NODE_OPTIONS='--experimental-vm-modules'`.
- CLI config resolution order for hosted commands: CLI flag → `KVCDN_*` env var → `~/.config/kvcdn/config.toml` → default. Default `api_url` and `issuer_url` point to the local stack (`http://localhost:8080` and `http://localhost:8080/oidc`).
- `kvcdn login` opens a browser by default; use `--no-browser` in headless/automated environments. The local e2e script automates the mock OIDC callback with `curl`.
- For remote backend deploys, create the Fly app first with `fly apps create kvcachestore` from `backend/`, then set secrets with `fly secrets set --app kvcachestore ...` before running the Dagger deploy pipeline.
- API keys are deterministic per org: `kv_<hex>` derived from `KVCDN_API_KEY_SEED` + org slug via HKDF-SHA256. Mint them with `POST /v1/admin/api-keys` using `KVCDN_ADMIN_SECRET`.
