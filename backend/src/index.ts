import "dotenv/config";
import Fastify from "fastify";
import type { FastifyInstance } from "fastify";
import { artifactsRoutes } from "./routes/artifacts.js";
import { apiKeyRoutes } from "./routes/api-keys.js";
import { oidcRoutes, getOidcKeyPair } from "./routes/oidc.js";
import { S3ArtifactStore } from "./stores/s3-artifact-store.js";
import type { ArtifactStore } from "./stores/artifact-store.js";

declare module "fastify" {
  interface FastifyInstance {
    artifactStore: ArtifactStore;
  }
}

function useMockOidc(): boolean {
  return !process.env.KVCDN_ISSUER_URL || process.env.KVCDN_MOCK_OIDC === "true";
}

export interface BuildOptions {
  artifactStore?: ArtifactStore;
}

export async function build(options: BuildOptions = {}): Promise<FastifyInstance> {
  const fastify = Fastify({ logger: true });

  fastify.decorate("artifactStore", options.artifactStore ?? new S3ArtifactStore());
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