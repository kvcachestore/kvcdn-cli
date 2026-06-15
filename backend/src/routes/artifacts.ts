import type { FastifyInstance, FastifyReply, FastifyRequest } from "fastify";
import { v4 as uuidv4 } from "uuid";
import { verifyBearer } from "../auth.js";
import { deleteObject, presignedPutUrl } from "../s3.js";
import { UploadMetaSchema } from "../types.js";

interface ArtifactsParams {
  project: string;
  artifact_id: string;
}

interface ArtifactsBody {
  name: string;
  size_bytes: number;
  sha256: string;
  dtype: string;
  num_tokens: number;
  num_layers: number;
  quantized: boolean;
}

export async function artifactsRoutes(fastify: FastifyInstance): Promise<void> {
  fastify.post<{
    Params: ArtifactsParams;
    Body: ArtifactsBody;
  }>("/v1/projects/:project/artifacts", async (request: FastifyRequest<{ Params: ArtifactsParams; Body: ArtifactsBody }>, reply: FastifyReply) => {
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

    const parseResult = UploadMetaSchema.safeParse(request.body);
    if (!parseResult.success) {
      return reply.status(400).send({ error: "Bad Request", details: parseResult.error.issues });
    }

    const { project } = request.params;
    const { name } = parseResult.data;
    const artifactId = uuidv4();
    const key = `artifacts/projects/${project}/${artifactId}/${name}`;
    const uploadUrl = await presignedPutUrl(key);

    return reply.status(201).send({ artifact_id: artifactId, upload_url: uploadUrl });
  });

  fastify.delete<{
    Params: ArtifactsParams;
  }>("/v1/projects/:project/artifacts/:artifact_id", async (request: FastifyRequest<{ Params: ArtifactsParams }>, reply: FastifyReply) => {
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

    const { project, artifact_id: artifactId } = request.params;
    const key = `artifacts/projects/${project}/${artifactId}`;
    await deleteObject(key);

    return reply.status(204).send();
  });
}
