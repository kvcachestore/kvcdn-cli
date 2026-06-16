import { S3Client, DeleteObjectCommand, GetObjectCommand, ListObjectsV2Command, PutObjectCommand } from "@aws-sdk/client-s3";
import { getSignedUrl } from "@aws-sdk/s3-request-presigner";
import type { Readable } from "node:stream";

let client: S3Client | undefined;

function getClient(): S3Client {
  if (client) return client;

  const endpoint = process.env.KVCDN_S3_ENDPOINT;
  const accessKeyId = process.env.KVCDN_S3_ACCESS_KEY;
  const secretAccessKey = process.env.KVCDN_S3_SECRET_KEY;

  if (!endpoint || !accessKeyId || !secretAccessKey) {
    throw new Error("S3 credentials are not configured");
  }

  client = new S3Client({
    region: "us-east-1",
    endpoint,
    forcePathStyle: true,
    credentials: { accessKeyId, secretAccessKey },
  });

  return client;
}

export async function presignedPutUrl(key: string, sizeBytes: number): Promise<string> {
  const bucket = process.env.KVCDN_S3_BUCKET;
  if (!bucket) {
    throw new Error("KVCDN_S3_BUCKET is not configured");
  }

  const command = new PutObjectCommand({
    Bucket: bucket,
    Key: key,
    ContentLength: sizeBytes,
  });
  return getSignedUrl(getClient(), command, { expiresIn: 300 });
}

export async function deleteObject(key: string): Promise<void> {
  const bucket = process.env.KVCDN_S3_BUCKET;
  if (!bucket) {
    throw new Error("KVCDN_S3_BUCKET is not configured");
  }

  const command = new DeleteObjectCommand({ Bucket: bucket, Key: key });
  await getClient().send(command);
}

export async function presignedGetUrl(key: string): Promise<string> {
  const bucket = process.env.KVCDN_S3_BUCKET;
  if (!bucket) {
    throw new Error("KVCDN_S3_BUCKET is not configured");
  }

  const command = new GetObjectCommand({ Bucket: bucket, Key: key });
  return getSignedUrl(getClient(), command, { expiresIn: 300 });
}

export async function putObject(key: string, body: Buffer | string, contentType?: string): Promise<void> {
  const bucket = process.env.KVCDN_S3_BUCKET;
  if (!bucket) {
    throw new Error("KVCDN_S3_BUCKET is not configured");
  }

  const command = new PutObjectCommand({
    Bucket: bucket,
    Key: key,
    Body: body,
    ContentType: contentType ?? "application/octet-stream",
  });
  await getClient().send(command);
}

export async function getObject(key: string): Promise<Buffer> {
  const bucket = process.env.KVCDN_S3_BUCKET;
  if (!bucket) {
    throw new Error("KVCDN_S3_BUCKET is not configured");
  }

  const command = new GetObjectCommand({ Bucket: bucket, Key: key });
  const response = await getClient().send(command);
  if (!response.Body) {
    throw new Error(`Object not found: ${key}`);
  }

  const stream = response.Body as Readable;
  const chunks: Buffer[] = [];
  for await (const chunk of stream) {
    chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
  }
  return Buffer.concat(chunks);
}

export interface ListedObject {
  key: string;
  lastModified?: Date;
  size?: number;
}

export interface ListObjectsPage {
  objects: ListedObject[];
  nextContinuationToken?: string;
}

export async function listObjects(prefix: string): Promise<ListedObject[]> {
  const page = await listObjectsPaginated(prefix, 1000);
  if (page.nextContinuationToken) {
    throw new Error("listObjects prefix returned more than 1000 objects; use listObjectsPaginated");
  }
  return page.objects;
}

export async function listObjectsPaginated(
  prefix: string,
  maxKeys: number,
  continuationToken?: string
): Promise<ListObjectsPage> {
  const bucket = process.env.KVCDN_S3_BUCKET;
  if (!bucket) {
    throw new Error("KVCDN_S3_BUCKET is not configured");
  }

  const command = new ListObjectsV2Command({
    Bucket: bucket,
    Prefix: prefix,
    MaxKeys: maxKeys,
    ContinuationToken: continuationToken,
  });
  const response = await getClient().send(command);
  const objects: ListedObject[] = [];
  for (const item of response.Contents ?? []) {
    if (item.Key) {
      objects.push({
        key: item.Key,
        lastModified: item.LastModified,
        size: item.Size,
      });
    }
  }
  return { objects, nextContinuationToken: response.NextContinuationToken };
}
