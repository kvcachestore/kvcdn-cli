import type { FastifyInstance, FastifyReply, FastifyRequest } from "fastify";
import { verifyBearer } from "../auth.js";

interface VerifyBody {
  api_key?: string;
}

export async function apiKeyRoutes(fastify: FastifyInstance): Promise<void> {
  fastify.post<{
    Body: VerifyBody;
  }>("/v1/api-keys/verify", async (request: FastifyRequest<{ Body: VerifyBody }>, reply: FastifyReply) => {
    const authHeader = request.headers.authorization;
    if (!authHeader || !authHeader.startsWith("Bearer ")) {
      return reply.status(401).send({ error: "Unauthorized" });
    }

    const token = authHeader.slice("Bearer ".length);
    try {
      await verifyBearer(token);
    } catch {
      return reply.status(401).send({ error: "Unauthorized" });
    }

    return reply.status(200).send({ customer_id: "kvcdn" });
  });
}
