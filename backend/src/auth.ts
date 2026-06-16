import { createHash, hkdfSync } from "node:crypto";
import { jwtVerify, createRemoteJWKSet } from "jose";
import { getOidcKeyPair } from "./routes/oidc.js";

export interface TokenPayload extends Record<string, unknown> {
  sub?: string;
  iss?: string;
  aud?: string | string[];
  exp?: number;
}

export interface VerifiedCustomer {
  tokenPayload: TokenPayload;
  customerId: string;
  namespace(org: string, project: string): string;
}

let jwksCache: ReturnType<typeof createRemoteJWKSet> | undefined;
let jwksUrlCache: string | undefined;

function isMockOidc(): boolean {
  return (
    !process.env.KVCDN_ISSUER_URL ||
    process.env.KVCDN_MOCK_OIDC === "true"
  );
}

async function resolveJwksUrl(discoveryBase: string): Promise<string> {
  if (jwksUrlCache) return jwksUrlCache;

  const discoveryUrl = new URL(".well-known/openid-configuration", discoveryBase);
  const response = await fetch(discoveryUrl.href);
  if (!response.ok) {
    throw new Error(`OIDC discovery failed: ${response.status} ${await response.text()}`);
  }

  const discovery = (await response.json()) as { jwks_uri?: string };
  const jwksUri = discovery.jwks_uri;
  if (!jwksUri || typeof jwksUri !== "string") {
    throw new Error("OIDC discovery document missing jwks_uri");
  }

  jwksUrlCache = jwksUri;
  return jwksUri;
}

async function getJwks(discoveryBase: string): Promise<ReturnType<typeof createRemoteJWKSet>> {
  if (jwksCache) return jwksCache;

  const jwksUrl = await resolveJwksUrl(discoveryBase);
  jwksCache = createRemoteJWKSet(new URL(jwksUrl));
  return jwksCache;
}

async function verifyMockToken(token: string): Promise<TokenPayload> {
  const { privateKey } = await getOidcKeyPair();
  const { payload } = await jwtVerify(token, privateKey, {
    issuer: process.env.KVCDN_ISSUER_URL,
    audience: process.env.KVCDN_CLIENT_ID ?? "kvcdn-cli",
  });
  return payload as TokenPayload;
}

export async function verifyToken(token: string): Promise<TokenPayload> {
  if (isMockOidc()) {
    return verifyMockToken(token);
  }

  const rawIssuerUrl = process.env.KVCDN_ISSUER_URL;
  if (!rawIssuerUrl) {
    throw new Error("KVCDN_ISSUER_URL is not configured");
  }

  const issuerUrl = rawIssuerUrl;
  const discoveryBase = issuerUrl.endsWith("/") ? issuerUrl : `${issuerUrl}/`;
  const audience = process.env.KVCDN_CLIENT_ID ?? "kvcdn-cli";

  const jwks = await getJwks(discoveryBase);
  const { payload } = await jwtVerify(token, jwks, {
    issuer: issuerUrl,
    audience,
  });

  return payload as TokenPayload;
}

export function clearJwksCache(): void {
  jwksCache = undefined;
  jwksUrlCache = undefined;
}

function looksLikeApiKey(token: string): boolean {
  // API keys are kv_ followed by a hex derived key. This is stricter than a
  // plain prefix so that JWTs (which are extremely unlikely to match) are not
  // misrouted to API-key verification.
  return /^kv_[0-9a-fA-F]{32,}$/.test(token);
}

export function getApiKeySeed(): string {
  const seed = process.env.KVCDN_API_KEY_SEED;
  if (!seed) {
    throw new Error("KVCDN_API_KEY_SEED is not configured");
  }
  return seed;
}

export function getConfiguredOrgs(): string[] {
  const orgs = process.env.KVCDN_API_KEY_ORGS;
  if (!orgs) return [];
  return orgs
    .split(",")
    .map((o) => o.trim().toLowerCase())
    .filter(Boolean);
}

// HKDF-SHA256 is the right primitive here: the secret is the seed; the org
// slug is the only thing that varies between customers. Argon2id would add
// latency without extra security because the inputs are high-entropy.
export function deriveApiKey(seed: string, orgSlug: string): string {
  const normalized = orgSlug.trim().toLowerCase();
  if (!normalized) {
    throw new Error("org slug must be non-empty");
  }
  const info = `kvcdn/api-key/v1/${normalized}`;
  const derived = hkdfSync("sha256", seed, Buffer.alloc(0), info, 32);
  return `kv_${Buffer.from(derived).toString("hex")}`;
}

// customer_id must be stable across restarts because it forms the S3 prefix and
// appears in every artifact's metadata.
export function deriveCustomerId(source: string): string {
  return createHash("sha256").update(source).digest("hex").slice(0, 32);
}

function makeNamespace(customerId: string): (org: string, project: string) => string {
  return (org: string, project: string) => `artifacts/customers/${customerId}/orgs/${org}/projects/${project}`;
}

function verifyApiKey(bearer: string): VerifiedCustomer {
  const seed = getApiKeySeed();
  const orgs = getConfiguredOrgs();
  if (orgs.length === 0) {
    throw new Error("KVCDN_API_KEY_ORGS is not configured");
  }
  for (const org of orgs) {
    const expected = deriveApiKey(seed, org);
    if (bearer === expected) {
      const customerId = deriveCustomerId(`org:${org}`);
      return { tokenPayload: { sub: `api-key:${org}` }, customerId, namespace: makeNamespace(customerId) };
    }
  }
  throw new Error("invalid API key");
}

export async function verifyBearer(bearer: string): Promise<VerifiedCustomer> {
  if (looksLikeApiKey(bearer)) {
    return verifyApiKey(bearer);
  }

  const payload = await verifyToken(bearer);
  const sub = payload.sub;
  if (!sub) {
    throw new Error("token missing sub claim");
  }
  const customerId = deriveCustomerId(`oidc:${sub}`);
  return { tokenPayload: payload, customerId, namespace: makeNamespace(customerId) };
}
