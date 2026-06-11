import { randomUUID } from "crypto";
import fs from "fs";
import path from "path";
import { db } from "./db";
import { config } from "./config";
import { extractTextFromBuffer, chunkText } from "./textExtraction";
import {
  generateEmbeddingsForDocument,
  embedMissingChunks,
} from "./embeddingService";

export class SyncService {
  async indexLocalFolder(): Promise<{ documentsSynced: number; ghostsRemoved: number }> {
    if (!config.localLaesFolder) {
      throw new Error(
        "LOCAL_LAES_FOLDER is not configured. Set it in backend/.env to a local folder synced from OneDrive.",
      );
    }

    const root = config.localLaesFolder;
    if (!fs.existsSync(root) || !fs.statSync(root).isDirectory()) {
      throw new Error(`LOCAL_LAES_FOLDER does not exist or is not a directory: ${root}`);
    }

    const files = this.walkFolder(root);
    const seenPaths = new Set<string>();

    let count = 0;
    for (const filePath of files) {
      const relPath = path.relative(root, filePath);
      if (!this.isSupportedFile(filePath)) continue;
      seenPaths.add(filePath);
      // Use the full path as a stable drive_item_id surrogate.
      await this.ingestLocalFile(filePath, relPath);
      count += 1;
    }

    // Purge ghost documents: rows whose source file no longer exists on disk
    // (renamed, moved, deleted, or left over from a previous folder layout).
    // The DB has been accumulating these across reorganizations; without this
    // step the bot keeps citing files that aren't there anymore.
    const ghostsRemoved = this.purgeGhostDocuments(seenPaths);

    // Backfill embeddings for any chunks that were created earlier but never
    // got an embedding row (e.g. previous Cohere runs that bailed mid-pass).
    // Without this, semanticSearch never sees those chunks.
    try {
      const filled = await embedMissingChunks();
      if (filled > 0) {
        // eslint-disable-next-line no-console
        console.log(`Backfilled embeddings for ${filled} chunk(s).`);
      }
    } catch (err) {
      // eslint-disable-next-line no-console
      console.warn(
        "Embedding backfill failed (will retry on next reindex):",
        (err as Error)?.message ?? err,
      );
    }

    return { documentsSynced: count, ghostsRemoved };
  }

  private purgeGhostDocuments(seenPaths: Set<string>): number {
    const rows = db
      .prepare(
        "SELECT id, drive_item_id, last_modified FROM documents ORDER BY last_modified DESC",
      )
      .all() as { id: string; drive_item_id: string; last_modified: string }[];

    // Identify duplicates: same drive_item_id used by more than one row. Keep
    // the most-recently-modified one (already first due to ORDER BY DESC).
    const keptPerDriveItem = new Set<string>();
    const toDelete: { id: string; reason: string }[] = [];
    for (const r of rows) {
      if (keptPerDriveItem.has(r.drive_item_id)) {
        toDelete.push({ id: r.id, reason: "duplicate" });
        continue;
      }
      keptPerDriveItem.add(r.drive_item_id);

      if (seenPaths.has(r.drive_item_id)) continue;
      // Only treat as stale if drive_item_id looks like a filesystem path AND
      // that path doesn't exist anymore. Avoids deleting rows from older sync
      // backends (e.g. OneDrive item IDs) we can't independently verify.
      if (!r.drive_item_id.startsWith("/")) continue;
      if (!fs.existsSync(r.drive_item_id)) {
        toDelete.push({ id: r.id, reason: "ghost" });
      }
    }

    if (toDelete.length === 0) return 0;

    const delDoc = db.prepare("DELETE FROM documents WHERE id = ?");
    const delChunks = db.prepare("DELETE FROM chunks WHERE document_id = ?");
    const delEmbeds = db.prepare(
      "DELETE FROM embeddings WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = ?)",
    );
    const tx = db.transaction(() => {
      for (const r of toDelete) {
        delEmbeds.run(r.id);
        delChunks.run(r.id);
        delDoc.run(r.id);
      }
    });
    tx();
    const ghosts = toDelete.filter((r) => r.reason === "ghost").length;
    const dupes = toDelete.filter((r) => r.reason === "duplicate").length;
    // eslint-disable-next-line no-console
    console.log(
      `Purged ${toDelete.length} document row(s): ${ghosts} ghost (missing on disk), ${dupes} duplicate.`,
    );
    return toDelete.length;
  }

  async syncOnce(): Promise<{ documentsSynced: number }> {
    // Backward-compatible alias for older callers.
    return this.indexLocalFolder();
  }

  private walkFolder(root: string): string[] {
    const results: string[] = [];

    const entries = fs.readdirSync(root, { withFileTypes: true });
    for (const entry of entries) {
      const fullPath = path.join(root, entry.name);
      if (entry.isDirectory()) {
        results.push(...this.walkFolder(fullPath));
      } else if (entry.isFile()) {
        results.push(fullPath);
      }
    }

    return results;
  }

  private isSupportedFile(filePath: string): boolean {
    const lower = filePath.toLowerCase();
    return [".pdf", ".docx", ".pptx", ".xlsx", ".txt", ".md"].some((ext) =>
      lower.endsWith(ext),
    );
  }

  private async ingestLocalFile(fullPath: string, relativePath: string): Promise<void> {
    const stat = fs.statSync(fullPath);
    const name = path.basename(fullPath);
    const driveItemId = fullPath;
    const webUrl = fullPath; // For now, just show the local path as a reference.
    const size = stat.size;
    const lastModified = stat.mtime.toISOString();
    const parentPath = path.dirname(relativePath);

    const existing = db
      .prepare("SELECT id, last_modified FROM documents WHERE drive_item_id = ?")
      .get(driveItemId) as { id: string; last_modified: string } | undefined;

    if (existing && existing.last_modified === lastModified) {
      // Recovery path: if a previous run inserted this doc but left it with
      // zero chunks (e.g. parser failure that's since been fixed), re-ingest
      // even though mtime is unchanged. Otherwise skip.
      const chunkCount = db
        .prepare("SELECT COUNT(*) AS c FROM chunks WHERE document_id = ?")
        .get(existing.id) as { c: number };
      if (chunkCount.c > 0) return;
    }

    const buffer = fs.readFileSync(fullPath);
    const text = await extractTextFromBuffer(buffer, fullPath);
    const { chunks } = chunkText(text);

    const docId = existing?.id ?? randomUUID();

    const tx = db.transaction(() => {
      db.prepare(
        `
        INSERT INTO documents (id, drive_item_id, name, path, web_url, last_modified, size)
        VALUES (@id, @drive_item_id, @name, @path, @web_url, @last_modified, @size)
        ON CONFLICT(id) DO UPDATE SET
          drive_item_id = excluded.drive_item_id,
          name = excluded.name,
          path = excluded.path,
          web_url = excluded.web_url,
          last_modified = excluded.last_modified,
          size = excluded.size
      `,
      ).run({
        id: docId,
        drive_item_id: driveItemId,
        name,
        path: parentPath,
        web_url: webUrl,
        last_modified: lastModified,
        size,
      });

      db.prepare(
        "DELETE FROM embeddings WHERE chunk_id IN (SELECT id FROM chunks WHERE document_id = ?)",
      ).run(docId);
      db.prepare("DELETE FROM chunks WHERE document_id = ?").run(docId);

      const insertChunk = db.prepare(
        `INSERT INTO chunks (id, document_id, chunk_index, text, location)
         VALUES (@id, @document_id, @chunk_index, @text, @location)`,
      );

      chunks.forEach((chunkTextValue, index) => {
        insertChunk.run({
          id: randomUUID(),
          document_id: docId,
          chunk_index: index,
          text: chunkTextValue,
          location: "",
        });
      });
    });

    tx();

    if (text.trim().length > 0) {
      await generateEmbeddingsForDocument(docId);
    }
  }
}

