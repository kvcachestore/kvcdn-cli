# Pocket ID on Fly.io

Private, branded Pocket ID deployment reachable only through a Cloudflare tunnel.

## Structure

- `fly.toml` — the Pocket ID app, no public service, only a private `flycast`/internal service.
- `cloudflared/fly.toml` — the tunnel sidecar that exposes `pocketid.kvcachestore.com` to the internet.
- `dagger/main.go` — Dagger build module that produces the branded image.

## Required secrets

Set on the `kvcachestore-pocket-id` Fly app:

```bash
flyctl secrets set --app kvcachestore-pocket-id \
  APP_ENV=production \
  PUBLIC_APP_URL=https://pocketid.kvcachestore.com \
  ENCRYPTION_KEY=<32-byte-hex> \
  DB_PROVIDER=sqlite \
  DB_CONNECTION_URL=/app/backend/data/kvcachestore-pocket-id.db
```

Set on the `kvcachestore-pocket-id-cloudflared` Fly app:

```bash
flyctl secrets set --app kvcachestore-pocket-id-cloudflared TUNNEL_TOKEN=<token>
```

## Deploy

```bash
# Create apps and volume
flyctl apps create kvcachestore-pocket-id
flyctl apps create kvcachestore-pocket-id-cloudflared
flyctl volumes create pocket_id_data --app kvcachestore-pocket-id --size 1 --region iad

# Deploy
cd kvcachestore-pocket-id
flyctl deploy
cd cloudflared
flyctl deploy
```

## Branding

The login page and authorize page branding is controlled in the Pocket ID admin UI. After creating the first admin account:

1. Go to `https://pocketid.kvcachestore.com/admin` and sign in as the admin user.
2. Update the **global login tagline** under Settings → General so it describes KV Cache Store accurately, e.g.:  
   _"Upload and share quantized LLM KV caches across machines."_
3. Update the **OIDC client authorize-page statement** for the `KV Cache Store` client under OIDC Clients → `KV Cache Store` → edit, e.g.:  
   _"KV Cache Store lets you upload and share quantized LLM KV caches between machines."_

## Back up the SQLite database

The live SQLite database is at `/app/data/pocket-id.db` inside the container, not under `/app/backend/data/`.

```bash
flyctl ssh console --app kvcachestore-pocket-id
# Inside the container:
cp /app/data/pocket-id.db /data/pocket-id-$(date +%F).db
```
