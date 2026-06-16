import { S3ArtifactStore } from "./stores/s3-artifact-store.js";

const singleton = new S3ArtifactStore();

export const presignedPutUrl = singleton.presignedUploadUrl.bind(singleton);
export const presignedGetUrl = singleton.presignedDownloadUrl.bind(singleton);
export const putObject = singleton.put.bind(singleton);
export const getObject = singleton.get.bind(singleton);
export const deleteObject = singleton.delete.bind(singleton);
export const listObjects = singleton.list.bind(singleton);
export const listObjectsPaginated = singleton.listPaginated.bind(singleton);

export type { ArtifactStore, ListPage, StoredObject } from "./stores/artifact-store.js";
export { S3ArtifactStore } from "./stores/s3-artifact-store.js";
export { MemoryArtifactStore } from "./stores/memory-artifact-store.js";
