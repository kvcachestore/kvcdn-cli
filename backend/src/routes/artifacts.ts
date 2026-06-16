import type { FastifyInstance, FastifyReply, FastifyRequest } from "fastify";
import { v4 as uuidv4 } from "uuid";
import { verifyBearer, type VerifiedCustomer } from "../auth.js";
import { deleteObject, getObject, listObjects, presignedGetUrl, presignedPutUrl, putObject } from "../s3.js";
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
  storage_dtype?: string;
  num_tokens: number;
  num_layers: number;
  quantized: boolean;
  customer_id?: string;
}

interface ArtifactMeta extends ArtifactsBody {
  artifact_id: string;
  created_at: string;
  customer_id: string;
}

function artifactPrefix(customerId: string, project: string, artifactId: string): string {
  return `artifacts/customers/${customerId}/projects/${project}/${artifactId}`;
}

function metaKey(customerId: string, project: string, artifactId: string): string {
  return `${artifactPrefix(customerId, project, artifactId)}/.meta.json`;
}

function dataKey(customerId: string, project: string, artifactId: string, name: string): string {
  return `${artifactPrefix(customerId, project, artifactId)}/${name}`;
}

async function requireAuth(request: FastifyRequest): Promise<VerifiedCustomer> {
  const authHeader = request.headers.authorization;
  if (!authHeader || !authHeader.startsWith("Bearer ")) {
    throw new Error("Unauthorized");
  }
  return verifyBearer(authHeader.slice("Bearer ".length));
}

export async function artifactsRoutes(fastify: FastifyInstance): Promise<void> {
  fastify.post<{
    Params: ArtifactsParams;
    Body: ArtifactsBody;
  }>("/v1/projects/:project/artifacts", async (request: FastifyRequest<{ Params: ArtifactsParams; Body: ArtifactsBody }>, reply: FastifyReply) => {
    let customer: VerifiedCustomer;
    try {
      customer = await requireAuth(request);
    } catch {
      return reply.status(401).send({ error: "Unauthorized" });
    }

    const parseResult = UploadMetaSchema.safeParse(request.body);
    if (!parseResult.success) {
      return reply.status(400).send({ error: "Bad Request", details: parseResult.error.issues });
    }

    const { project } = request.params;
    const customerId = customer.customerId;
    const meta = parseResult.data;
    const artifactId = uuidv4();
    const dataKeyPath = dataKey(customerId, project, artifactId, meta.name);
    const metaKeyPath = metaKey(customerId, project, artifactId);
    const uploadUrl = await presignedPutUrl(dataKeyPath);

    const artifactMeta: ArtifactMeta = {
      ...meta,
      customer_id: customerId,
      artifact_id: artifactId,
      created_at: new Date().toISOString(),
    };
    await putObject(metaKeyPath, Buffer.from(JSON.stringify(artifactMeta), "utf-8"), "application/json");

    return reply.status(201).send({
      artifact_id: artifactId,
      upload_url: uploadUrl,
    });
  });

  fastify.get<{
    Params: ArtifactsParams;
  }>("/v1/projects/:project/artifacts", async (request: FastifyRequest<{ Params: ArtifactsParams }>, reply: FastifyReply) => {
    let customer: VerifiedCustomer;
    try {
      customer = await requireAuth(request);
    } catch {
      return reply.status(401).send({ error: "Unauthorized" });
    }

    const { project } = request.params;
    const prefix = `artifacts/customers/${customer.customerId}/projects/${project}/`;
    const objects = await listObjects(prefix);

    const artifacts: ArtifactMeta[] = [];
    const seen = new Set<string>();
    for (const item of objects) {
      if (!item.key?.endsWith("/.meta.json")) continue;
      const parts = item.key.split("/");
      const artifactId = parts[5];
      if (!artifactId || seen.has(artifactId)) continue;
      seen.add(artifactId);
      try {
        const raw = await getObject(item.key);
        const parsed = JSON.parse(raw.toString("utf-8")) as ArtifactMeta;
        artifacts.push(parsed);
      } catch (err) {
        fastify.log.warn({ key: item.key, err }, "failed to parse artifact metadata");
      }
    }

    return reply.status(200).send({ artifacts });
  });

  fastify.get<{
    Params: ArtifactsParams;
  }>("/v1/projects/:project/artifacts/:artifact_id/download", async (request: FastifyRequest<{ Params: ArtifactsParams }>, reply: FastifyReply) => {
    let customer: VerifiedCustomer;
    try {
      customer = await requireAuth(request);
    } catch {
      return reply.status(401).send({ error: "Unauthorized" });
    }

    const { project, artifact_id: artifactId } = request.params;
    const metaKeyPath = metaKey(customer.customerId, project, artifactId);
    let meta: ArtifactMeta;
    try {
      const raw = await getObject(metaKeyPath);
      meta = JSON.parse(raw.toString("utf-8")) as ArtifactMeta;
    } catch {
      return reply.status(404).send({ error: "Artifact not found" });
    }

    if (meta.customer_id !== customer.customerId) {
      return reply.status(404).send({ error: "Artifact not found" });
    }

    const dataKeyPath = dataKey(customer.customerId, project, artifactId, meta.name);
    const downloadUrl = await presignedGetUrl(dataKeyPath);
    return reply.status(200).send({ artifact_id: artifactId, download_url: downloadUrl });
  });

  fastify.delete<{
    Params: ArtifactsParams;
  }>("/v1/projects/:project/artifacts/:artifact_id", async (request: FastifyRequest<{ Params: ArtifactsParams }>, reply: FastifyReply) => {
    let customer: VerifiedCustomer;
    try {
      customer = await requireAuth(request);
    } catch {
      return reply.status(401).send({ error: "Unauthorized" });
    }

    const { project, artifact_id: artifactId } = request.params;
    const metaKeyPath = metaKey(customer.customerId, project, artifactId);
    let meta: ArtifactMeta | undefined;
    try {
      const raw = await getObject(metaKeyPath);
      meta = JSON.parse(raw.toString("utf-8")) as ArtifactMeta;
    } catch {
      return reply.status(404).send({ error: "Artifact not found" });
    }

    if (meta!.customer_id !== customer.customerId) {
      return reply.status(404).send({ error: "Artifact not found" });
    }

    const prefix = artifactPrefix(customer.customerId, project, artifactId);
    const objects = await listObjects(prefix + "/");
    for (const item of objects) {
      if (item.key) {
        await deleteObject(item.key);
      }
    }

    return reply.status(204).send();
  });
}
