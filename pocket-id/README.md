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

## Back up the SQLite database

```bash
flyctl ssh console --app kvcachestore-pocket-id
sqlite3 /app/backend/data/kvcachestore-pocket-id.db ".backup /data/kvcachestore-pocket-id-$(date +%F).db"
```
