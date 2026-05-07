import { db } from "./db";
import { config } from "./config";
import { AnswerSource } from "./types";

type Vector = number[];
const TOKEN_WINDOW_MS = 60_000;
const TOKEN_BUDGET_PER_MINUTE = 90_000;
let tokenWindowStart = Date.now();
let tokensUsedInWindow = 0;

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

function estimateTokens(text: string): number {
  // Coarse estimate for English text: ~4 chars/token.
  return Math.max(1, Math.ceil(text.length / 4));
}

async function waitForTokenBudget(texts: string[]): Promise<void> {
  const neededTokens = texts.reduce((sum, text) => sum + estimateTokens(text), 0);
  const now = Date.now();
  if (now - tokenWindowStart >= TOKEN_WINDOW_MS) {
    tokenWindowStart = now;
    tokensUsedInWindow = 0;
  }
  if (tokensUsedInWindow + neededTokens <= TOKEN_BUDGET_PER_MINUTE) {
    tokensUsedInWindow += neededTokens;
    return;
  }

  const waitMs = TOKEN_WINDOW_MS - (now - tokenWindowStart) + 250;
  if (waitMs > 0) {
    await sleep(waitMs);
  }
  tokenWindowStart = Date.now();
  tokensUsedInWindow = neededTokens;
}

async function embedTexts(texts: string[], isQuery = false, attempt = 0): Promise<Vector[]> {
  if (!config.cohereApiKey) {
    throw new Error("COHERE_API_KEY is required for embeddings.");
  }

  if (texts.length === 0) return [];
  await waitForTokenBudget(texts);

  const res = await fetch("https://api.cohere.com/v2/embed", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${config.cohereApiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      texts,
      model: "embed-english-v3.0",
      input_type: isQuery ? "search_query" : "search_document",
      embedding_types: ["float"],
    }),
  });
  if (!res.ok) {
    const err = await res.text();
    if (res.status === 429 && attempt < 6) {
      const retryAfterHeader = res.headers.get("retry-after");
      const retryAfterMs = retryAfterHeader ? Number(retryAfterHeader) * 1000 : 0;
      const backoffMs = Math.max(65_000, Math.max(2000 * 2 ** attempt, retryAfterMs || 0));
      await sleep(backoffMs);
      return embedTexts(texts, isQuery, attempt + 1);
    }
    throw new Error(`Cohere embed failed: ${res.status} ${err}`);
  }
  const data = (await res.json()) as { embeddings?: { float?: number[][] } };
  return data.embeddings?.float ?? [];
}

async function embedText(text: string, isQuery = false): Promise<Vector> {
  const vectors = await embedTexts([text], isQuery);
  return vectors[0] ?? [];
}

export async function generateEmbeddingsForDocument(documentId: string): Promise<void> {
  const chunks = db
    .prepare(
      `SELECT id, text
       FROM chunks
       WHERE document_id = ?`,
    )
    .all(documentId) as { id: string; text: string }[];

  const insertEmbedding = db.prepare(
    `INSERT OR REPLACE INTO embeddings (chunk_id, embedding)
     VALUES (@chunk_id, @embedding)`,
  );

  const batchSize = 8;
  for (let i = 0; i < chunks.length; i += batchSize) {
    const batch = chunks.slice(i, i + batchSize);
    const vectors = await embedTexts(
      batch.map((chunk) => chunk.text),
      false,
    );
    if (vectors.length !== batch.length) {
      throw new Error(
        `Cohere embed returned ${vectors.length} vectors for ${batch.length} chunks.`,
      );
    }
    for (let j = 0; j < batch.length; j += 1) {
      insertEmbedding.run({
        chunk_id: batch[j].id,
        embedding: JSON.stringify(vectors[j]),
      });
    }
  }
}

function cosineSimilarity(a: Vector, b: Vector): number {
  let dot = 0;
  let normA = 0;
  let normB = 0;
  const length = Math.min(a.length, b.length);

  for (let i = 0; i < length; i += 1) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }

  if (!normA || !normB) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

export async function semanticSearch(
  query: string,
  topK = 8,
  minSimilarity = 0,
): Promise<(AnswerSource & { chunkText: string })[]> {
  const queryEmbedding = await embedText(query, true);

  const rows = db
    .prepare(
      `SELECT
         e.chunk_id,
         e.embedding,
         c.text as chunk_text,
         c.document_id,
         d.name as document_name,
         d.web_url as web_url
       FROM embeddings e
       JOIN chunks c ON c.id = e.chunk_id
       JOIN documents d ON d.id = c.document_id`,
    )
    .all() as {
    chunk_id: string;
    embedding: string;
    chunk_text: string;
    document_id: string;
    document_name: string;
    web_url: string;
  }[];

  const scored = rows.map((row) => {
    const vector = JSON.parse(row.embedding) as Vector;
    const score = cosineSimilarity(queryEmbedding, vector);
    return { score, row };
  });

  scored.sort((a, b) => b.score - a.score);

  const unique: (AnswerSource & { chunkText: string })[] = [];
  const seen = new Set<string>();
  for (const { score, row } of scored) {
    if (minSimilarity > 0 && score < minSimilarity) {
      continue;
    }
    const key = `${row.web_url}::${row.chunk_text}`;
    if (seen.has(key)) continue;
    seen.add(key);
    unique.push({
      documentId: row.document_id,
      documentName: row.document_name,
      webUrl: row.web_url,
      snippet: row.chunk_text,
      chunkText: row.chunk_text,
    });
    if (unique.length >= topK) break;
  }
  return unique;
}

