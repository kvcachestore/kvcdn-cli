import { S3Client, DeleteObjectCommand, PutObjectCommand } from "@aws-sdk/client-s3";
import { getSignedUrl } from "@aws-sdk/s3-request-presigner";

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

export async function presignedPutUrl(key: string): Promise<string> {
  const bucket = process.env.KVCDN_S3_BUCKET;
  if (!bucket) {
    throw new Error("KVCDN_S3_BUCKET is not configured");
  }

  const command = new PutObjectCommand({ Bucket: bucket, Key: key });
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
