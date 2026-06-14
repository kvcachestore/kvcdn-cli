import { jwtVerify, createRemoteJWKSet } from "jose";

export interface TokenPayload extends Record<string, unknown> {
  sub?: string;
  iss?: string;
  aud?: string | string[];
  exp?: number;
}

let jwksCache: ReturnType<typeof createRemoteJWKSet> | undefined;
let jwksUrlCache: string | undefined;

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

export async function verifyToken(token: string): Promise<TokenPayload> {
  const rawIssuerUrl = process.env.KVCDN_ISSUER_URL;
  if (!rawIssuerUrl) {
    throw new Error("KVCDN_ISSUER_URL is not configured");
  }

  const issuerUrl = rawIssuerUrl.replace(/\/$/, "");
  const discoveryBase = issuerUrl.endsWith("/") ? issuerUrl : `${issuerUrl}/`;
  const audience = process.env.KVCDN_CLIENT_ID;
  if (!audience) {
    throw new Error("KVCDN_CLIENT_ID is not configured");
  }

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
