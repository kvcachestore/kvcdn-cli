import { jest } from "@jest/globals";

const storedObjects = new Map();

export const presignedPutUrl = jest.fn(async (key) => `https://s3.test.example/test-bucket/${key}?presigned=true`);

export const presignedGetUrl = jest.fn(async (key) => `https://s3.test.example/test-bucket/${key}?download=true`);

export const putObject = jest.fn(async (key, body) => {
  storedObjects.set(key, Buffer.isBuffer(body) ? body : Buffer.from(body, "utf-8"));
});

export const getObject = jest.fn(async (key) => {
  const value = storedObjects.get(key);
  if (!value) throw new Error(`Object not found: ${key}`);
  return value;
});

export const deleteObject = jest.fn(async (key) => {
  storedObjects.delete(key);
});

export const listObjects = jest.fn(async (prefix) => {
  return Array.from(storedObjects.keys())
    .filter((key) => key.startsWith(prefix))
    .map((key) => ({ key, lastModified: new Date(), size: storedObjects.get(key)?.length ?? 0 }));
});
