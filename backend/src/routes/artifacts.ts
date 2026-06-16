import { createHash } from "node:crypto";
import type { FastifyInstance, FastifyReply, FastifyRequest } from "fastify";
import { v4 as uuidv4 } from "uuid";
import { verifyBearer, type VerifiedCustomer } from "../auth.js";
import { UploadMetaSchema } from "../types.js";

interface ArtifactsParams {
  org: string;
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
}

interface ArtifactMeta extends ArtifactsBody {
  artifact_id: string;
  created_at: string;
  customer_id: string;
  visibility: "public" | "private";
}

function artifactPrefix(org: string, customerId: string, project: string, artifactId: string): string {
  return `artifacts/customers/${customerId}/orgs/${org}/projects/${project}/${artifactId}`;
}

function metaKey(org: string, customerId: string, project: string, artifactId: string): string {
  return `${artifactPrefix(org, customerId, project, artifactId)}/.meta.json`;
}

function dataKey(org: string, customerId: string, project: string, artifactId: string, name: string): string {
  return `${artifactPrefix(org, customerId, project, artifactId)}/${name}`;
}

function publicMetaKey(org: string, project: string, artifactId: string): string {
  return `artifacts/public/orgs/${org}/projects/${project}/${artifactId}/.meta.json`;
}

function isValidArtifactId(id: string): boolean {
  return /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(id);
}

async function requireAuth(request: FastifyRequest): Promise<VerifiedCustomer> {
  const authHeader = request.headers.authorization;
  if (!authHeader || !authHeader.startsWith("Bearer ")) {
    throw new Error("Unauthorized");
  }
  return verifyBearer(authHeader.slice("Bearer ".length));
}

function isNotFoundError(err: unknown): boolean {
  if (err instanceof Error) {
    const name = (err as { name?: string }).name ?? "";
    return (
      name === "NoSuchKey" ||
      /not found/i.test(err.message)
    );
  }
  return false;
}

async function optionalAuth(request: FastifyRequest): Promise<VerifiedCustomer | undefined> {
  const authHeader = request.headers.authorization;
  if (!authHeader || !authHeader.startsWith("Bearer ")) {
    return undefined;
  }
  try {
    return await verifyBearer(authHeader.slice("Bearer ".length));
  } catch {
    return undefined;
  }
}

async function findPublicArtifact(
  org: string,
  project: string,
  artifactId: string,
  fastify: FastifyInstance
): Promise<{ customerId: string; meta: ArtifactMeta } | undefined> {
  try {
    const raw = await fastify.artifactStore.get(publicMetaKey(org, project, artifactId));
    const meta = JSON.parse(raw.toString("utf-8")) as ArtifactMeta;
    if (meta.visibility === "public" && meta.artifact_id === artifactId) {
      return { customerId: meta.customer_id, meta };
    }
  } catch {
    // No public pointer found.
  }
  return undefined;
}

export async function artifactsRoutes(fastify: FastifyInstance): Promise<void> {
  fastify.post<{
    Params: ArtifactsParams;
    Body: ArtifactsBody;
  }>("/v1/orgs/:org/projects/:project/artifacts", async (request: FastifyRequest<{ Params: ArtifactsParams; Body: ArtifactsBody }>, reply: FastifyReply) => {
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

    const { org, project } = request.params;
    const customerId = customer.customerId;
    const meta = parseResult.data;
    const artifactId = uuidv4();
    const dataKeyPath = dataKey(org, customerId, project, artifactId, meta.name);
    const metaKeyPath = metaKey(org, customerId, project, artifactId);
    const uploadUrl = await fastify.artifactStore.presignedUploadUrl(dataKeyPath, meta.size_bytes);

    const artifactMeta: ArtifactMeta = {
      ...meta,
      customer_id: customerId,
      artifact_id: artifactId,
      created_at: new Date().toISOString(),
      visibility: meta.visibility ?? "private",
    };
    await fastify.artifactStore.put(metaKeyPath, Buffer.from(JSON.stringify(artifactMeta), "utf-8"), "application/json");
    if (artifactMeta.visibility === "public") {
      await fastify.artifactStore.put(
        publicMetaKey(org, project, artifactId),
        Buffer.from(JSON.stringify(artifactMeta), "utf-8"),
        "application/json"
      );
    }

    return reply.status(201).send({
      artifact_id: artifactId,
      upload_url: uploadUrl,
    });
  });

  fastify.get<{
    Params: ArtifactsParams;
    Querystring: { limit?: string; continuation?: string };
  }>("/v1/orgs/:org/projects/:project/artifacts", async (request: FastifyRequest<{ Params: ArtifactsParams; Querystring: { limit?: string; continuation?: string } }>, reply: FastifyReply) => {
    let customer: VerifiedCustomer;
    try {
      customer = await requireAuth(request);
    } catch {
      return reply.status(401).send({ error: "Unauthorized" });
    }

    const { org, project } = request.params;
    const rawLimit = request.query.limit;
    const limit = Math.min(Math.max(Number(rawLimit) || 100, 1), 1000);
    const continuation = request.query.continuation;

    const prefix = `artifacts/customers/${customer.customerId}/orgs/${org}/projects/${project}/`;
    const page = await fastify.artifactStore.listPaginated(prefix, limit, continuation);

    const artifacts: ArtifactMeta[] = [];
    const seen = new Set<string>();
    for (const item of page.objects) {
      if (!item.key?.endsWith("/.meta.json")) continue;
      const parts = item.key.split("/");
      const artifactId = parts[7];
      if (!artifactId || seen.has(artifactId)) continue;
      seen.add(artifactId);
      try {
        const raw = await fastify.artifactStore.get(item.key);
        const parsed = JSON.parse(raw.toString("utf-8")) as ArtifactMeta;
        artifacts.push(parsed);
      } catch (err) {
        fastify.log.warn({ key: item.key, err }, "failed to parse artifact metadata");
      }
    }

    return reply.status(200).send({
      artifacts,
      continuation_token: page.nextContinuationToken,
    });
  });

  fastify.get<{
    Params: ArtifactsParams;
  }>("/v1/orgs/:org/projects/:project/artifacts/:artifact_id/download", async (request: FastifyRequest<{ Params: ArtifactsParams }>, reply: FastifyReply) => {
    const customer = await optionalAuth(request);
    const { org, project, artifact_id: artifactId } = request.params;
    if (!isValidArtifactId(artifactId)) {
      return reply.status(400).send({ error: "invalid artifact_id" });
    }

    // Authenticated owners can fetch their own artifacts (public or private).
    if (customer) {
      const metaKeyPath = metaKey(org, customer.customerId, project, artifactId);
      try {
        const raw = await fastify.artifactStore.get(metaKeyPath);
        const meta = JSON.parse(raw.toString("utf-8")) as ArtifactMeta;
        if (meta.customer_id === customer.customerId) {
          const dataKeyPath = dataKey(org, customer.customerId, project, artifactId, meta.name);
          const downloadUrl = await fastify.artifactStore.presignedDownloadUrl(dataKeyPath);
          return reply.status(200).send({ artifact_id: artifactId, download_url: downloadUrl });
        }
      } catch (err) {
        if (!isNotFoundError(err)) {
          fastify.log.error({ err }, "failed to read owner artifact metadata");
          return reply.status(500).send({ error: "Internal server error" });
        }
        // fall through to public lookup
      }
    }

    // Public artifacts may be fetched without authentication.
    const publicArtifact = await findPublicArtifact(org, project, artifactId, fastify);
    if (publicArtifact) {
      const { customerId, meta } = publicArtifact;
      const dataKeyPath = dataKey(org, customerId, project, artifactId, meta.name);
      const downloadUrl = await fastify.artifactStore.presignedDownloadUrl(dataKeyPath);
      return reply.status(200).send({ artifact_id: artifactId, download_url: downloadUrl });
    }

    return reply.status(customer ? 404 : 401).send({ error: customer ? "Artifact not found" : "Unauthorized" });
  });

  fastify.delete<{
    Params: ArtifactsParams;
  }>("/v1/orgs/:org/projects/:project/artifacts/:artifact_id", async (request: FastifyRequest<{ Params: ArtifactsParams }>, reply: FastifyReply) => {
    let customer: VerifiedCustomer;
    try {
      customer = await requireAuth(request);
    } catch {
      return reply.status(401).send({ error: "Unauthorized" });
    }

    const { org, project, artifact_id: artifactId } = request.params;
    if (!isValidArtifactId(artifactId)) {
      return reply.status(400).send({ error: "invalid artifact_id" });
    }
    const metaKeyPath = metaKey(org, customer.customerId, project, artifactId);
    let meta: ArtifactMeta | undefined;
    try {
      const raw = await fastify.artifactStore.get(metaKeyPath);
      meta = JSON.parse(raw.toString("utf-8")) as ArtifactMeta;
    } catch {
      return reply.status(404).send({ error: "Artifact not found" });
    }

    if (meta!.customer_id !== customer.customerId) {
      return reply.status(404).send({ error: "Artifact not found" });
    }

    const prefix = artifactPrefix(org, customer.customerId, project, artifactId);
    const objects = await fastify.artifactStore.list(prefix + "/");
    for (const item of objects) {
      if (item.key) {
        await fastify.artifactStore.delete(item.key);
      }
    }
    if (meta!.visibility === "public") {
      await fastify.artifactStore.delete(publicMetaKey(org, project, artifactId));
    }

    return reply.status(204).send();
  });

  fastify.post<{
    Params: ArtifactsParams;
  }>("/v1/orgs/:org/projects/:project/artifacts/:artifact_id/complete", async (request: FastifyRequest<{ Params: ArtifactsParams }>, reply: FastifyReply) => {
    let customer: VerifiedCustomer;
    try {
      customer = await requireAuth(request);
    } catch {
      return reply.status(401).send({ error: "Unauthorized" });
    }

    const { org, project, artifact_id: artifactId } = request.params;
    if (!isValidArtifactId(artifactId)) {
      return reply.status(400).send({ error: "invalid artifact_id" });
    }
    const metaKeyPath = metaKey(org, customer.customerId, project, artifactId);
    let meta: ArtifactMeta;
    try {
      const raw = await fastify.artifactStore.get(metaKeyPath);
      meta = JSON.parse(raw.toString("utf-8")) as ArtifactMeta;
    } catch {
      return reply.status(404).send({ error: "Artifact not found" });
    }

    if (meta.customer_id !== customer.customerId) {
      return reply.status(404).send({ error: "Artifact not found" });
    }

    const dataKeyPath = dataKey(org, customer.customerId, project, artifactId, meta.name);
    let data: Buffer;
    try {
      data = await fastify.artifactStore.get(dataKeyPath);
    } catch {
      return reply.status(400).send({ error: "Artifact data not found" });
    }

    if (data.length !== meta.size_bytes) {
      return reply.status(400).send({
        error: "size mismatch",
        expected: meta.size_bytes,
        actual: data.length,
      });
    }

    const actualSha256 = createHash("sha256").update(data).digest("hex");
    if (actualSha256 !== meta.sha256.toLowerCase()) {
      return reply.status(400).send({ error: "sha256 mismatch", expected: meta.sha256, actual: actualSha256 });
    }

    return reply.status(200).send({ artifact_id: artifactId, sha256: actualSha256 });
  });
}
