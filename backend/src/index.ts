import "dotenv/config";
import Fastify from "fastify";
import type { FastifyInstance } from "fastify";
import { artifactsRoutes } from "./routes/artifacts.js";
import { apiKeyRoutes } from "./routes/api-keys.js";
import { oidcRoutes, getOidcKeyPair } from "./routes/oidc.js";
import { S3ArtifactStore } from "./stores/s3-artifact-store.js";
import type { ArtifactStore } from "./stores/artifact-store.js";
import { S3MetadataStore } from "./stores/s3-metadata-store.js";
import type { MetadataStore } from "./stores/metadata-store.js";
import { OwnerOrPublicAccessPolicy } from "./stores/access-policy.js";
import type { AccessPolicy } from "./stores/access-policy.js";
import { OidcOrApiKeyIdentityVerifier } from "./stores/identity-verifier.js";
import type { IdentityVerifier } from "./stores/identity-verifier.js";
import { HashedTenantResolver } from "./stores/tenant-resolver.js";
import type { TenantResolver } from "./stores/tenant-resolver.js";

declare module "fastify" {
  interface FastifyInstance {
    artifactStore: ArtifactStore;
    metadataStore: MetadataStore;
    accessPolicy: AccessPolicy;
    identityVerifier: IdentityVerifier;
    tenantResolver: TenantResolver;
  }
}

function useMockOidc(): boolean {
  return !process.env.KVCDN_ISSUER_URL || process.env.KVCDN_MOCK_OIDC === "true";
}

export interface BuildOptions {
  artifactStore?: ArtifactStore;
  metadataStore?: MetadataStore;
  accessPolicy?: AccessPolicy;
  identityVerifier?: IdentityVerifier;
  tenantResolver?: TenantResolver;
}

export async function build(options: BuildOptions = {}): Promise<FastifyInstance> {
  const fastify = Fastify({ logger: true });

  const artifactStore = options.artifactStore ?? new S3ArtifactStore();
  fastify.decorate("artifactStore", artifactStore);
  fastify.decorate("metadataStore", options.metadataStore ?? new S3MetadataStore(artifactStore));
  fastify.decorate("accessPolicy", options.accessPolicy ?? new OwnerOrPublicAccessPolicy());
  fastify.decorate("identityVerifier", options.identityVerifier ?? new OidcOrApiKeyIdentityVerifier());
  fastify.decorate("tenantResolver", options.tenantResolver ?? new HashedTenantResolver());
  fastify.get("/health", async () => ({ status: "ok" }));
  fastify.register(artifactsRoutes);
  fastify.register(apiKeyRoutes);

  if (useMockOidc()) {
    fastify.register(oidcRoutes, { prefix: "/oidc" });
  }

  return fastify;
}

export async function buildAndInit(options: BuildOptions = {}): Promise<FastifyInstance> {
  const app = await build(options);
  if (useMockOidc()) {
    await getOidcKeyPair();
  }
  return app;
}

async function start(): Promise<void> {
  const fastify = await buildAndInit();
  const rawPort = process.env.KVCDN_API_PORT ?? "3000";
  const port = Number(rawPort);
  if (!Number.isInteger(port) || port < 1 || port > 65535) {
    console.error(`KVCDN_API_PORT must be an integer between 1 and 65535, got: ${rawPort}`);
    process.exit(1);
  }
  const host = process.env.KVCDN_HOST ?? "0.0.0.0";

  try {
    await fastify.listen({ port, host });
    console.log(`Server listening at http://${host}:${port}`);
  } catch (err) {
    fastify.log.error(err);
    process.exit(1);
  }
}

if (import.meta.url === new URL(process.argv[1] ?? "", `file://${process.cwd()}/`).href) {
  void start();
}

export { artifactsRoutes };