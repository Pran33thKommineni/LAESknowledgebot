import { db } from "./db";
import { config } from "./config";
import { AnswerSource } from "./types";
import { recordUsageEvent } from "./usageService";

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

async function embedTexts(
  texts: string[],
  isQuery = false,
  attempt = 0,
  failFast = false,
): Promise<Vector[]> {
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
  const estimatedInputTokens = texts.reduce((sum, text) => sum + estimateTokens(text), 0);
  const operation = isQuery ? "embed_query" : "embed_document";

  if (!res.ok) {
    const err = await res.text();
    recordUsageEvent({
      provider: "cohere",
      operation,
      apiCalls: 1,
      inputTokens: estimatedInputTokens,
      success: false,
      errorMessage: `HTTP ${res.status}`,
    });
    const quotaExhausted =
      /trial key|limited to \d+ api calls|monthly|billing|payment required/i.test(err);
    if (res.status === 429 && !quotaExhausted && !failFast && attempt < 6) {
      const retryAfterHeader = res.headers.get("retry-after");
      const retryAfterMs = retryAfterHeader ? Number(retryAfterHeader) * 1000 : 0;
      const backoffMs = Math.max(65_000, Math.max(2000 * 2 ** attempt, retryAfterMs || 0));
      await sleep(backoffMs);
      return embedTexts(texts, isQuery, attempt + 1, failFast);
    }
    throw new Error(`Cohere embed failed: ${res.status} ${err}`);
  }
  const data = (await res.json()) as {
    embeddings?: { float?: number[][] };
    meta?: { billed_units?: { input_tokens?: number } };
  };
  const billedTokens = data.meta?.billed_units?.input_tokens ?? estimatedInputTokens;
  recordUsageEvent({
    provider: "cohere",
    operation,
    apiCalls: 1,
    inputTokens: billedTokens,
    totalTokens: billedTokens,
    success: true,
  });
  return data.embeddings?.float ?? [];
}

async function embedText(text: string, isQuery = false, failFast = false): Promise<Vector> {
  const vectors = await embedTexts([text], isQuery, 0, failFast);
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

  await embedChunkRows(chunks);
}

/**
 * Backfill embeddings for any chunk that has no row in the embeddings table.
 * Returns the number of chunks newly embedded.
 */
export async function embedMissingChunks(): Promise<number> {
  const missing = db
    .prepare(
      `SELECT c.id, c.text
       FROM chunks c
       LEFT JOIN embeddings e ON e.chunk_id = c.id
       WHERE e.chunk_id IS NULL AND length(c.text) > 0`,
    )
    .all() as { id: string; text: string }[];

  if (missing.length === 0) return 0;
  await embedChunkRows(missing);
  return missing.length;
}

async function embedChunkRows(chunks: { id: string; text: string }[]): Promise<void> {
  if (chunks.length === 0) return;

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

const STOP_WORDS = new Set([
  "a",
  "an",
  "the",
  "and",
  "or",
  "but",
  "in",
  "on",
  "at",
  "to",
  "for",
  "of",
  "with",
  "by",
  "from",
  "is",
  "are",
  "was",
  "were",
  "be",
  "been",
  "being",
  "have",
  "has",
  "had",
  "do",
  "does",
  "did",
  "will",
  "would",
  "could",
  "should",
  "may",
  "might",
  "can",
  "how",
  "what",
  "when",
  "where",
  "who",
  "which",
  "why",
  "i",
  "me",
  "my",
  "we",
  "our",
  "you",
  "your",
  "it",
  "its",
  "this",
  "that",
  "these",
  "those",
]);

function queryTerms(query: string): string[] {
  const seen = new Set<string>();
  const terms: string[] = [];
  for (const raw of query.toLowerCase().split(/[^a-z0-9]+/)) {
    if (raw.length < 3 || STOP_WORDS.has(raw) || seen.has(raw)) continue;
    seen.add(raw);
    terms.push(raw);
  }
  return terms;
}

function keywordSearch(
  query: string,
  topK = 8,
  minSimilarity = 0,
): (AnswerSource & { chunkText: string })[] {
  const terms = queryTerms(query);
  if (terms.length === 0) return [];

  const rows = db
    .prepare(
      `SELECT
         c.text as chunk_text,
         c.document_id,
         d.name as document_name,
         d.web_url as web_url
       FROM chunks c
       JOIN documents d ON d.id = c.document_id
       WHERE length(c.text) > 0`,
    )
    .all() as {
    chunk_text: string;
    document_id: string;
    document_name: string;
    web_url: string;
  }[];

  const scored = rows.map((row) => {
    const haystack = row.chunk_text.toLowerCase();
    let score = 0;
    for (const term of terms) {
      if (haystack.includes(term)) {
        score += 1;
        const re = new RegExp(term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "g");
        score += (haystack.match(re)?.length ?? 1) * 0.1;
      }
    }
    return { score: score / terms.length, row };
  });

  scored.sort((a, b) => b.score - a.score);

  const maxScore = scored[0]?.score ?? 0;
  const threshold =
    minSimilarity > 0 && maxScore > 0
      ? Math.min(minSimilarity, maxScore * 0.35)
      : 0;

  const unique: (AnswerSource & { chunkText: string })[] = [];
  const seen = new Set<string>();
  for (const { score, row } of scored) {
    if (score < threshold) continue;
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
  let queryEmbedding: Vector | null = null;
  try {
    queryEmbedding = await embedText(query, true, true);
  } catch (err) {
    // Cohere trial/monthly caps are common during dev; keyword search keeps QA alive.
    // eslint-disable-next-line no-console
    console.warn(
      "Cohere query embed failed; falling back to keyword search:",
      (err as Error)?.message ?? err,
    );
    recordUsageEvent({
      provider: "cohere",
      operation: "keyword_fallback",
      apiCalls: 0,
      inputTokens: estimateTokens(query),
      success: true,
    });
    return keywordSearch(query, topK, minSimilarity);
  }

  if (!queryEmbedding.length) {
    return keywordSearch(query, topK, minSimilarity);
  }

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

