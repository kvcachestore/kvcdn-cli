#!/usr/bin/env bash
set -euo pipefail

# End-to-end local Kubernetes verification for kvcdn.
# Creates a kind cluster with a local registry, deploys MinIO + kvcdn API,
# then logs in through the mock OIDC provider and uploads a dummy artifact.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
CLUSTER_NAME="${KVCDN_CLUSTER_NAME:-kvcdn-local}"
REGISTRY_PORT="${KVCDN_REGISTRY_PORT:-5001}"
API_LOCAL_PORT="${KVCDN_API_LOCAL_PORT:-8080}"
MINIO_API_PORT="${KVCDN_MINIO_API_PORT:-9000}"
MINIO_CONSOLE_PORT="${KVCDN_MINIO_CONSOLE_PORT:-9001}"
API_IMAGE="localhost:${REGISTRY_PORT}/kvcdn-api:local"
CLI_IMAGE="localhost:${REGISTRY_PORT}/kvcdn-cli:local"

export KVCDN_API_URL="http://localhost:${API_LOCAL_PORT}"
export KVCDN_ISSUER_URL="http://localhost:${API_LOCAL_PORT}/oidc"
export KVCDN_CLIENT_ID="kvcdn-cli"

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
log() { echo "[e2e] $*"; }
fail() { echo "[e2e] ERROR: $*" >&2; exit 1; }

cleanup_pids=()
cleanup() {
  log "cleaning up port-forwards..."
  local p
  for p in "${cleanup_pids[@]}"; do
    kill "$p" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT

require() {
  for cmd in "$@"; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
      fail "required command not found: $cmd"
    fi
  done
}

wait_for_pod() {
  local ns="$1"
  local selector="$2"
  local timeout="${3:-120s}"
  kubectl -n "$ns" wait --for=condition=ready pod -l "$selector" --timeout="$timeout"
}

# -----------------------------------------------------------------------------
# Pre-flight
# -----------------------------------------------------------------------------
require kind kubectl docker helm cargo curl jq

log "repo root: ${REPO_ROOT}"
cd "$REPO_ROOT"

# -----------------------------------------------------------------------------
# Cluster + registry
# -----------------------------------------------------------------------------
if ! kind get clusters | grep -qx "$CLUSTER_NAME"; then
  log "creating kind cluster ${CLUSTER_NAME}..."
  "${SCRIPT_DIR}/kind-with-registry.sh"
else
  log "kind cluster ${CLUSTER_NAME} already exists"
fi

# Ensure registry is reachable.
if ! curl -fsS "http://localhost:${REGISTRY_PORT}/v2/_catalog" >/dev/null; then
  fail "local registry not responding on localhost:${REGISTRY_PORT}"
fi

# -----------------------------------------------------------------------------
# Build images
# -----------------------------------------------------------------------------
log "building CLI binary..."
cargo build --release

log "building backend image ${API_IMAGE}..."
docker build -t "$API_IMAGE" backend/
log "pushing backend image..."
docker push "$API_IMAGE"

log "building CLI image ${CLI_IMAGE}..."
docker build -t "$CLI_IMAGE" .
log "pushing CLI image..."
docker push "$CLI_IMAGE"

# -----------------------------------------------------------------------------
# Deploy MinIO
# -----------------------------------------------------------------------------
log "deploying MinIO..."
kubectl apply -f deploy/local/namespace/storage.yaml
helm repo add minio https://charts.min.io 2>/dev/null || true
helm repo update minio
if ! helm list -n storage -q | grep -qx minio; then
  helm install minio minio/minio -n storage -f deploy/local/minio/minio-values.yaml --wait --timeout 180s
else
  helm upgrade minio minio/minio -n storage -f deploy/local/minio/minio-values.yaml --wait --timeout 180s
fi
wait_for_pod storage "app=minio" 180s

# -----------------------------------------------------------------------------
# Deploy kvcdn API
# -----------------------------------------------------------------------------
log "deploying kvcdn API..."
kubectl apply -f deploy/local/namespace/kvcdn.yaml
kubectl apply -f deploy/local/backend/configmap.yaml
kubectl apply -f deploy/local/backend/secret.yaml
kubectl apply -f deploy/local/backend/deployment.yaml
kubectl apply -f deploy/local/backend/service.yaml
wait_for_pod kvcdn "app=kvcdn-api" 180s

# -----------------------------------------------------------------------------
# Port-forwards
# -----------------------------------------------------------------------------
log "starting port-forwards..."
kubectl -n kvcdn port-forward "svc/kvcdn-api" "${API_LOCAL_PORT}:3000" >/tmp/kvcdn-api-pf.log 2>&1 &
cleanup_pids+=("$!")

kubectl -n storage port-forward "svc/minio" "${MINIO_API_PORT}:9000" "${MINIO_CONSOLE_PORT}:9001" >/tmp/minio-pf.log 2>&1 &
cleanup_pids+=("$!")

# Wait for services to be reachable.
for _ in $(seq 1 30); do
  if curl -fsS "http://localhost:${API_LOCAL_PORT}/health" >/dev/null 2>&1 && \
     curl -fsS "http://localhost:${MINIO_API_PORT}" >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

if ! curl -fsS "http://localhost:${API_LOCAL_PORT}/health" >/dev/null; then
  fail "kvcdn API health check failed"
fi
if ! curl -fsS "http://localhost:${MINIO_API_PORT}" >/dev/null; then
  fail "MinIO health check failed"
fi

log "OIDC discovery: $(curl -fsS "http://localhost:${API_LOCAL_PORT}/oidc/.well-known/openid-configuration" | jq -r .issuer)"

# -----------------------------------------------------------------------------
# Create dummy artifact
# -----------------------------------------------------------------------------
ARTIFACT_DIR="$(mktemp -d)"
ARTIFACT_PATH="${ARTIFACT_DIR}/e2e-dummy.kv"
log "creating dummy artifact at ${ARTIFACT_PATH}..."
printf 'e2e-dummy-content-%s' "$(date +%s)" > "$ARTIFACT_PATH"
cat > "${ARTIFACT_PATH}.json" <<'EOF'
{
  "model_name": "e2e-model",
  "num_layers": 2,
  "num_tokens": 8,
  "dtype": "F16",
  "nbytes": 0,
  "quantized": false
}
EOF

# -----------------------------------------------------------------------------
# Login via mock OIDC (automated auth-code + PKCE)
# -----------------------------------------------------------------------------
log "running kvcdn login..."
LOGIN_OUT="/tmp/kvcdn-login.out"
LOGIN_ERR="/tmp/kvcdn-login.err"
rm -f "$LOGIN_OUT" "$LOGIN_ERR"

"${REPO_ROOT}/target/release/kvcdn" login --no-browser > "$LOGIN_OUT" 2> "$LOGIN_ERR" &
LOGIN_PID=$!

# Poll for the printed authorization URL.
AUTH_URL=""
for _ in $(seq 1 50); do
  AUTH_URL=$(grep -oE 'http://localhost:[0-9]+/oidc/auth\?[^ ]+' "$LOGIN_OUT" | head -n1 || true)
  if [[ -n "$AUTH_URL" ]]; then
    break
  fi
  sleep 0.2
done

if [[ -z "$AUTH_URL" ]]; then
  log "login stdout:"
  cat "$LOGIN_OUT" || true
  log "login stderr:"
  cat "$LOGIN_ERR" || true
  fail "failed to extract authorization URL from kvcdn login output"
fi

log "captured auth URL: ${AUTH_URL}"
log "triggering OIDC callback..."
# The mock /oidc/auth endpoint redirects to the CLI callback server.
if ! curl -fsSL "$AUTH_URL" >/dev/null; then
  fail "OIDC callback request failed"
fi

if ! wait "$LOGIN_PID"; then
  log "login stdout:"
  cat "$LOGIN_OUT" || true
  log "login stderr:"
  cat "$LOGIN_ERR" || true
  fail "kvcdn login failed"
fi

if ! grep -q "Login successful\." "$LOGIN_OUT"; then
  fail "login did not report success"
fi
log "login succeeded"

# -----------------------------------------------------------------------------
# Upload artifact
# -----------------------------------------------------------------------------
log "running kvcdn upload..."
UPLOAD_OUT="/tmp/kvcdn-upload.out"
"${REPO_ROOT}/target/release/kvcdn" upload "$ARTIFACT_PATH" --name e2e-dummy --project default | tee "$UPLOAD_OUT"
ARTIFACT_ID=$(grep -oE 'Uploaded .* as artifact [^ ]+$' "$UPLOAD_OUT" | sed 's/.* as artifact //' | tr -d '\n')
if [[ -z "$ARTIFACT_ID" ]]; then
  fail "failed to extract artifact_id from kvcdn upload output"
fi
log "uploaded artifact id: ${ARTIFACT_ID}"

# -----------------------------------------------------------------------------
# Verify in MinIO
# -----------------------------------------------------------------------------
log "verifying artifact in MinIO..."
BUCKET="artifacts"
# List objects under the default org/project prefix.
OBJECTS=$(curl -fsS "http://localhost:${MINIO_API_PORT}/${BUCKET}?prefix=artifacts/customers/" \
  -u minioadmin:minioadmin | xmllint --format - 2>/dev/null || true)

if [[ -z "$OBJECTS" ]] || ! echo "$OBJECTS" | grep -q "<Key>artifacts/customers/.*/orgs/default/projects/default/"; then
  fail "no artifact found in MinIO bucket ${BUCKET} under artifacts/customers/*/orgs/default/projects/default/"
fi

log "verified artifact in MinIO:"
echo "$OBJECTS" | grep "<Key>" | head -n5

# -----------------------------------------------------------------------------
# List artifacts
# -----------------------------------------------------------------------------
log "running kvcdn list..."
LIST_OUT="/tmp/kvcdn-list.out"
"${REPO_ROOT}/target/release/kvcdn" list --project default | tee "$LIST_OUT"
if ! grep -q "$ARTIFACT_ID" "$LIST_OUT"; then
  fail "kvcdn list did not include uploaded artifact ${ARTIFACT_ID}"
fi
log "list includes artifact ${ARTIFACT_ID}"

# -----------------------------------------------------------------------------
# Download artifact
# -----------------------------------------------------------------------------
DOWNLOAD_PATH="${ARTIFACT_DIR}/e2e-downloaded.kv"
log "running kvcdn download to ${DOWNLOAD_PATH}..."
"${REPO_ROOT}/target/release/kvcdn" download "$ARTIFACT_ID" --project default --output "$DOWNLOAD_PATH"

UPLOAD_SHA=$(sha256sum "$ARTIFACT_PATH" | awk '{ print $1 }')
DOWNLOAD_SHA=$(sha256sum "$DOWNLOAD_PATH" | awk '{ print $1 }')
if [[ "$UPLOAD_SHA" != "$DOWNLOAD_SHA" ]]; then
  fail "downloaded artifact sha256 mismatch: upload=${UPLOAD_SHA} download=${DOWNLOAD_SHA}"
fi
log "downloaded artifact sha256 matches original (${UPLOAD_SHA})"

# -----------------------------------------------------------------------------
# Delete artifact
# -----------------------------------------------------------------------------
log "running kvcdn delete..."
"${REPO_ROOT}/target/release/kvcdn" delete "$ARTIFACT_ID" --project default --yes

LIST_AFTER="/tmp/kvcdn-list-after.out"
"${REPO_ROOT}/target/release/kvcdn" list --project default | tee "$LIST_AFTER"
if grep -q "$ARTIFACT_ID" "$LIST_AFTER"; then
  fail "kvcdn list still includes deleted artifact ${ARTIFACT_ID}"
fi
log "deleted artifact ${ARTIFACT_ID} no longer appears in list"

log "=========================================="
log "e2e verification passed"
log "=========================================="
