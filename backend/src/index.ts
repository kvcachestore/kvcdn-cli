import "dotenv/config";
import Fastify from "fastify";
import type { FastifyInstance } from "fastify";
import { artifactsRoutes } from "./routes/artifacts.js";
import { apiKeyRoutes } from "./routes/api-keys.js";
import { oidcRoutes, getOidcKeyPair } from "./routes/oidc.js";

function useMockOidc(): boolean {
  return !process.env.KVCDN_ISSUER_URL || process.env.KVCDN_MOCK_OIDC === "true";
}

export async function build(): Promise<FastifyInstance> {
  const fastify = Fastify({ logger: false });

  fastify.get("/health", async () => ({ status: "ok" }));
  fastify.register(artifactsRoutes);
  fastify.register(apiKeyRoutes);

  if (useMockOidc()) {
    fastify.register(oidcRoutes, { prefix: "/oidc" });
  }

  return fastify;
}

export async function buildAndInit(): Promise<FastifyInstance> {
  const app = await build();
  if (useMockOidc()) {
    await getOidcKeyPair();
  }
  return app;
}

async function start(): Promise<void> {
  const fastify = await buildAndInit();
  const port = Number(process.env.KVCDN_API_PORT ?? "3000");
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