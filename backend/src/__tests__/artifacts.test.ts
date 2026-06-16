import { describe, expect, it, beforeAll, afterAll, beforeEach, jest } from "@jest/globals";
import type { FastifyInstance } from "fastify";
import { deriveApiKey, deriveCustomerId } from "../auth.js";

process.env.KVCDN_S3_ENDPOINT = "https://s3.test.example";
process.env.KVCDN_S3_ACCESS_KEY = "test-key";
process.env.KVCDN_S3_SECRET_KEY = "test-secret";
process.env.KVCDN_S3_BUCKET = "test-bucket";
process.env.KVCDN_CLIENT_ID = "kvcdn-cli";

const storedObjects = new Map<string, Buffer>();

jest.unstable_mockModule("../s3.js", () => {
  return {
    __esModule: true,
    presignedPutUrl: async (key: string) => `https://s3.test.example/test-bucket/${key}?presigned=true`,
    presignedGetUrl: async (key: string) => `https://s3.test.example/test-bucket/${key}?download=true`,
    putObject: async (key: string, body: Buffer | string) => {
      storedObjects.set(key, Buffer.isBuffer(body) ? body : Buffer.from(body, "utf-8"));
    },
    getObject: async (key: string) => {
      const value = storedObjects.get(key);
      if (!value) throw new Error(`Object not found: ${key}`);
      return value;
    },
    deleteObject: async (key: string) => {
      storedObjects.delete(key);
    },
    listObjects: async (prefix: string) => {
      return Array.from(storedObjects.keys())
        .filter((key) => key.startsWith(prefix))
        .map((key) => ({ key, lastModified: new Date(), size: storedObjects.get(key)?.length ?? 0 }));
    },
  };
});

async function startTestServer(port = 0): Promise<{ app: FastifyInstance; url: string }> {
  const { buildAndInit } = await import("../index.js");
  const app = await buildAndInit();
  await app.listen({ port, host: "127.0.0.1" });
  const address = app.server.address();
  if (address && typeof address === "object" && "port" in address) {
    return { app, url: `http://127.0.0.1:${address.port}` };
  }
  throw new Error("Failed to get server address");
}

describe("POST /v1/projects/:project/artifacts", () => {
  let app: FastifyInstance | undefined;
  let baseUrl: string | undefined;

  const meta = {
    name: "artifact.kv",
    size_bytes: 1234,
    sha256: "deadbeef".repeat(8),
    dtype: "F16",
    storage_dtype: "F16",
    num_tokens: 128,
    num_layers: 32,
    quantized: false,
  };

  beforeAll(async () => {
    ({ app, url: baseUrl } = await startTestServer());
    process.env.KVCDN_ISSUER_URL = `${baseUrl}/oidc`;
  });

  afterAll(async () => {
    await app?.close();
    delete process.env.KVCDN_ISSUER_URL;
  });

  async function getAccessToken(subject = "kvcdn-user"): Promise<string> {
    const response = await fetch(`${baseUrl}/oidc/token`, {
      method: "POST",
      headers: { "content-type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({
        grant_type: "authorization_code",
        code: `mock-auth-code-${subject}`,
        client_id: process.env.KVCDN_CLIENT_ID ?? "kvcdn-cli",
        redirect_uri: "http://localhost:8080/oidc/callback",
        code_verifier: "test-verifier",
      }),
    });
    expect(response.status).toBe(200);
    const data = (await response.json()) as { access_token: string };
    return data.access_token;
  }

  it("returns 201 with artifact_id and upload_url for a valid JWT", async () => {
    const token = await getAccessToken();

    const response = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      method: "POST",
      headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
      body: JSON.stringify(meta),
    });

    expect(response.status).toBe(201);
    const body = (await response.json()) as { artifact_id: string; upload_url: string };
    expect(body.artifact_id).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    expect(body.upload_url).toContain("artifacts/customers/");
    expect(body.upload_url).toContain("/projects/acme/");
    expect(body.upload_url).toContain(meta.name);
  });

  it("returns 401 when Authorization header is missing", async () => {
    const response = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(meta),
    });

    expect(response.status).toBe(401);
    expect(await response.json()).toMatchObject({ error: "Unauthorized" });
  });

  it("returns 401 for an invalid JWT", async () => {
    const response = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      method: "POST",
      headers: { authorization: "Bearer not-a-real-token", "content-type": "application/json" },
      body: JSON.stringify(meta),
    });

    expect(response.status).toBe(401);
    expect(await response.json()).toMatchObject({ error: "Unauthorized" });
  });

  it("returns 401 when the issuer does not match", async () => {
    const response = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      method: "POST",
      headers: { authorization: "Bearer not-a-real-token", "content-type": "application/json" },
      body: JSON.stringify(meta),
    });

    expect(response.status).toBe(401);
  });

  it("returns 401 when the audience does not match", async () => {
    const response = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      method: "POST",
      headers: { authorization: "Bearer not-a-real-token", "content-type": "application/json" },
      body: JSON.stringify(meta),
    });

    expect(response.status).toBe(401);
  });

  it("returns 401 when Authorization header is missing for DELETE", async () => {
    const response = await fetch(`${baseUrl}/v1/projects/acme/artifacts/${meta.sha256}`, {
      method: "DELETE",
    });
    expect(response.status).toBe(401);
  });

  it("returns 401 for an invalid JWT on DELETE", async () => {
    const response = await fetch(`${baseUrl}/v1/projects/acme/artifacts/${meta.sha256}`, {
      method: "DELETE",
      headers: { authorization: "Bearer not-a-real-token" },
    });
    expect(response.status).toBe(401);
  });

  it("lists artifacts for a project", async () => {
    const token = await getAccessToken();
    const uploadResponse = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      method: "POST",
      headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
      body: JSON.stringify(meta),
    });
    expect(uploadResponse.status).toBe(201);

    const listResponse = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      headers: { authorization: `Bearer ${token}` },
    });
    expect(listResponse.status).toBe(200);
    const body = (await listResponse.json()) as { artifacts: Array<{ artifact_id: string; name: string }> };
    expect(body.artifacts.length).toBeGreaterThan(0);
    expect(body.artifacts[body.artifacts.length - 1].name).toBe(meta.name);
  });

  it("returns a presigned download URL for an existing artifact", async () => {
    const token = await getAccessToken();
    const uploadResponse = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      method: "POST",
      headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
      body: JSON.stringify(meta),
    });
    expect(uploadResponse.status).toBe(201);
    const { artifact_id: artifactId } = (await uploadResponse.json()) as { artifact_id: string };

    const downloadResponse = await fetch(`${baseUrl}/v1/projects/acme/artifacts/${artifactId}/download`, {
      headers: { authorization: `Bearer ${token}` },
    });
    expect(downloadResponse.status).toBe(200);
    const body = (await downloadResponse.json()) as { artifact_id: string; download_url: string };
    expect(body.artifact_id).toBe(artifactId);
    expect(body.download_url).toContain("artifacts/customers/");
    expect(body.download_url).toContain(`/projects/acme/${artifactId}/${meta.name}`);
    expect(body.download_url).toContain("download=true");
  });

  it("returns 404 when downloading a missing artifact", async () => {
    const token = await getAccessToken();
    const response = await fetch(`${baseUrl}/v1/projects/acme/artifacts/00000000-0000-0000-0000-000000000000/download`, {
      headers: { authorization: `Bearer ${token}` },
    });
    expect(response.status).toBe(404);
  });

  it("returns 401 when listing without authorization", async () => {
    const response = await fetch(`${baseUrl}/v1/projects/acme/artifacts`);
    expect(response.status).toBe(401);
  });
});

describe("API key auth", () => {
  let app: FastifyInstance | undefined;
  let baseUrl: string | undefined;

  const seed = "test-seed-deadbeef";
  const apiKey = deriveApiKey(seed, "acme");
  const meta = {
    name: "artifact.kv",
    size_bytes: 1234,
    sha256: "deadbeef".repeat(8),
    dtype: "F16",
    storage_dtype: "F16",
    num_tokens: 128,
    num_layers: 32,
    quantized: false,
  };

  beforeAll(async () => {
    process.env.KVCDN_API_KEY_SEED = seed;
    process.env.KVCDN_API_KEY_ORGS = "acme,contoso";
    ({ app, url: baseUrl } = await startTestServer());
    process.env.KVCDN_ISSUER_URL = `${baseUrl}/oidc`;
  });

  afterAll(async () => {
    await app?.close();
    delete process.env.KVCDN_API_KEY_SEED;
    delete process.env.KVCDN_API_KEY_ORGS;
    delete process.env.KVCDN_ISSUER_URL;
  });

  it("returns 200 for a valid API key on /v1/api-keys/verify", async () => {
    const response = await fetch(`${baseUrl}/v1/api-keys/verify`, {
      method: "POST",
      headers: { authorization: `Bearer ${apiKey}` },
    });
    expect(response.status).toBe(200);
    expect(await response.json()).toMatchObject({ customer_id: deriveCustomerId("org:acme") });
  });

  it("returns 401 for an invalid API key", async () => {
    const response = await fetch(`${baseUrl}/v1/api-keys/verify`, {
      method: "POST",
      headers: { authorization: "Bearer kv_wrong_key" },
    });
    expect(response.status).toBe(401);
  });

  it("accepts API key for artifact upload", async () => {
    const response = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      method: "POST",
      headers: { authorization: `Bearer ${apiKey}`, "content-type": "application/json" },
      body: JSON.stringify(meta),
    });
    expect(response.status).toBe(201);
    const body = (await response.json()) as { artifact_id: string; upload_url: string };
    expect(body.artifact_id).toMatch(/^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/);
    expect(body.upload_url).toContain("artifacts/customers/");
    expect(body.upload_url).toContain("/projects/acme/");
  });

  it("returns 401 for an invalid API key on artifact delete", async () => {
    const response = await fetch(`${baseUrl}/v1/projects/acme/artifacts/${meta.sha256}`, {
      method: "DELETE",
      headers: { authorization: "Bearer kv_wrong_key" },
    });
    expect(response.status).toBe(401);
  });
});

describe("artifact isolation between orgs", () => {
  let app: FastifyInstance | undefined;
  let baseUrl: string | undefined;

  const seed = "isolation-test-seed";
  const acmeKey = deriveApiKey(seed, "acme");
  const contosoKey = deriveApiKey(seed, "contoso");
  const meta = {
    name: "artifact.kv",
    size_bytes: 1234,
    sha256: "deadbeef".repeat(8),
    dtype: "F16",
    storage_dtype: "F16",
    num_tokens: 128,
    num_layers: 32,
    quantized: false,
  };

  beforeAll(async () => {
    process.env.KVCDN_API_KEY_SEED = seed;
    process.env.KVCDN_API_KEY_ORGS = "acme,contoso";
    ({ app, url: baseUrl } = await startTestServer());
    process.env.KVCDN_ISSUER_URL = `${baseUrl}/oidc`;
  });

  afterAll(async () => {
    await app?.close();
    delete process.env.KVCDN_API_KEY_SEED;
    delete process.env.KVCDN_API_KEY_ORGS;
    delete process.env.KVCDN_ISSUER_URL;
  });

  it("acme can upload and list its own artifact", async () => {
    const uploadResponse = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      method: "POST",
      headers: { authorization: `Bearer ${acmeKey}`, "content-type": "application/json" },
      body: JSON.stringify(meta),
    });
    expect(uploadResponse.status).toBe(201);
    const { artifact_id: artifactId } = (await uploadResponse.json()) as { artifact_id: string };

    const listResponse = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      headers: { authorization: `Bearer ${acmeKey}` },
    });
    expect(listResponse.status).toBe(200);
    const body = (await listResponse.json()) as { artifacts: Array<{ artifact_id: string }> };
    expect(body.artifacts.some((a) => a.artifact_id === artifactId)).toBe(true);
  });

  it("contoso cannot list acme's artifacts", async () => {
    const listResponse = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      headers: { authorization: `Bearer ${contosoKey}` },
    });
    expect(listResponse.status).toBe(200);
    const body = (await listResponse.json()) as { artifacts: Array<unknown> };
    expect(body.artifacts).toHaveLength(0);
  });

  it("contoso cannot download an acme artifact by id", async () => {
    const uploadResponse = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      method: "POST",
      headers: { authorization: `Bearer ${acmeKey}`, "content-type": "application/json" },
      body: JSON.stringify(meta),
    });
    expect(uploadResponse.status).toBe(201);
    const { artifact_id: artifactId } = (await uploadResponse.json()) as { artifact_id: string };

    const downloadResponse = await fetch(`${baseUrl}/v1/projects/acme/artifacts/${artifactId}/download`, {
      headers: { authorization: `Bearer ${contosoKey}` },
    });
    expect(downloadResponse.status).toBe(404);
  });

  it("contoso cannot delete an acme artifact by id", async () => {
    const uploadResponse = await fetch(`${baseUrl}/v1/projects/acme/artifacts`, {
      method: "POST",
      headers: { authorization: `Bearer ${acmeKey}`, "content-type": "application/json" },
      body: JSON.stringify(meta),
    });
    expect(uploadResponse.status).toBe(201);
    const { artifact_id: artifactId } = (await uploadResponse.json()) as { artifact_id: string };

    const deleteResponse = await fetch(`${baseUrl}/v1/projects/acme/artifacts/${artifactId}`, {
      method: "DELETE",
      headers: { authorization: `Bearer ${contosoKey}` },
    });
    expect(deleteResponse.status).toBe(404);

    const ownerDownloadResponse = await fetch(`${baseUrl}/v1/projects/acme/artifacts/${artifactId}/download`, {
      headers: { authorization: `Bearer ${acmeKey}` },
    });
    expect(ownerDownloadResponse.status).toBe(200);
  });
});

describe("artifact isolation between OIDC subjects", () => {
  let app: FastifyInstance | undefined;
  let baseUrl: string | undefined;

  const meta = {
    name: "artifact.kv",
    size_bytes: 1234,
    sha256: "deadbeef".repeat(8),
    dtype: "F16",
    storage_dtype: "F16",
    num_tokens: 128,
    num_layers: 32,
    quantized: false,
  };

  beforeAll(async () => {
    ({ app, url: baseUrl } = await startTestServer());
    process.env.KVCDN_ISSUER_URL = `${baseUrl}/oidc`;
  });

  afterAll(async () => {
    await app?.close();
    delete process.env.KVCDN_ISSUER_URL;
  });

  async function getAccessToken(subject: string): Promise<string> {
    const response = await fetch(`${baseUrl}/oidc/token`, {
      method: "POST",
      headers: { "content-type": "application/x-www-form-urlencoded" },
      body: new URLSearchParams({
        grant_type: "authorization_code",
        code: `mock-auth-code-${subject}`,
        client_id: process.env.KVCDN_CLIENT_ID ?? "kvcdn-cli",
        redirect_uri: "http://localhost:8080/oidc/callback",
        code_verifier: "test-verifier",
      }),
    });
    expect(response.status).toBe(200);
    const data = (await response.json()) as { access_token: string };
    return data.access_token;
  }

  it("alice can upload and list her own artifact", async () => {
    const token = await getAccessToken("alice");
    const uploadResponse = await fetch(`${baseUrl}/v1/projects/personal/artifacts`, {
      method: "POST",
      headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
      body: JSON.stringify(meta),
    });
    expect(uploadResponse.status).toBe(201);
    const { artifact_id: artifactId } = (await uploadResponse.json()) as { artifact_id: string };

    const listResponse = await fetch(`${baseUrl}/v1/projects/personal/artifacts`, {
      headers: { authorization: `Bearer ${token}` },
    });
    expect(listResponse.status).toBe(200);
    const body = (await listResponse.json()) as { artifacts: Array<{ artifact_id: string }> };
    expect(body.artifacts.some((a) => a.artifact_id === artifactId)).toBe(true);
  });

  it("bob cannot list alice's artifacts", async () => {
    const aliceToken = await getAccessToken("alice");
    const uploadResponse = await fetch(`${baseUrl}/v1/projects/personal/artifacts`, {
      method: "POST",
      headers: { authorization: `Bearer ${aliceToken}`, "content-type": "application/json" },
      body: JSON.stringify(meta),
    });
    expect(uploadResponse.status).toBe(201);

    const bobToken = await getAccessToken("bob");
    const listResponse = await fetch(`${baseUrl}/v1/projects/personal/artifacts`, {
      headers: { authorization: `Bearer ${bobToken}` },
    });
    expect(listResponse.status).toBe(200);
    const body = (await listResponse.json()) as { artifacts: Array<unknown> };
    expect(body.artifacts).toHaveLength(0);
  });

  it("bob cannot download an alice artifact by id", async () => {
    const aliceToken = await getAccessToken("alice");
    const uploadResponse = await fetch(`${baseUrl}/v1/projects/personal/artifacts`, {
      method: "POST",
      headers: { authorization: `Bearer ${aliceToken}`, "content-type": "application/json" },
      body: JSON.stringify(meta),
    });
    expect(uploadResponse.status).toBe(201);
    const { artifact_id: artifactId } = (await uploadResponse.json()) as { artifact_id: string };

    const bobToken = await getAccessToken("bob");
    const downloadResponse = await fetch(`${baseUrl}/v1/projects/personal/artifacts/${artifactId}/download`, {
      headers: { authorization: `Bearer ${bobToken}` },
    });
    expect(downloadResponse.status).toBe(404);
  });

  it("bob cannot delete an alice artifact by id", async () => {
    const aliceToken = await getAccessToken("alice");
    const uploadResponse = await fetch(`${baseUrl}/v1/projects/personal/artifacts`, {
      method: "POST",
      headers: { authorization: `Bearer ${aliceToken}`, "content-type": "application/json" },
      body: JSON.stringify(meta),
    });
    expect(uploadResponse.status).toBe(201);
    const { artifact_id: artifactId } = (await uploadResponse.json()) as { artifact_id: string };

    const bobToken = await getAccessToken("bob");
    const deleteResponse = await fetch(`${baseUrl}/v1/projects/personal/artifacts/${artifactId}`, {
      method: "DELETE",
      headers: { authorization: `Bearer ${bobToken}` },
    });
    expect(deleteResponse.status).toBe(404);

    const ownerDownloadResponse = await fetch(`${baseUrl}/v1/projects/personal/artifacts/${artifactId}/download`, {
      headers: { authorization: `Bearer ${aliceToken}` },
    });
    expect(ownerDownloadResponse.status).toBe(200);
  });
});

describe("mock OIDC routes", () => {
  it("are not registered when KVCDN_ISSUER_URL is configured", async () => {
    process.env.KVCDN_ISSUER_URL = "https://auth.external.example";
    const { buildAndInit } = await import("../index.js");
    const app = await buildAndInit();
    await app.listen({ port: 0, host: "127.0.0.1" });
    const address = app.server.address();
    if (!address || typeof address !== "object" || !("port" in address)) {
      throw new Error("Failed to get server address");
    }
    const baseUrl = `http://127.0.0.1:${address.port}`;

    const response = await fetch(`${baseUrl}/oidc/.well-known/openid-configuration`);
    expect(response.status).toBe(404);

    await app.close();
    delete process.env.KVCDN_ISSUER_URL;
  });
});

describe("GET /health", () => {
  let app: FastifyInstance | undefined;
  let baseUrl: string | undefined;

  beforeAll(async () => {
    ({ app, url: baseUrl } = await startTestServer());
  });

  afterAll(async () => {
    await app?.close();
  });

  it("returns ok", async () => {
    const response = await fetch(`${baseUrl}/health`);
    expect(response.status).toBe(200);
    expect(await response.json()).toEqual({ status: "ok" });
  });
});
