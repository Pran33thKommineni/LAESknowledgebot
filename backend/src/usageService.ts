import { db } from "./db";

export type UsageProvider = "cohere" | "groq";
export type UsageOperation =
  | "embed_query"
  | "embed_document"
  | "chat_completion"
  | "keyword_fallback";

export interface UsageEventInput {
  provider: UsageProvider;
  operation: UsageOperation;
  apiCalls?: number;
  inputTokens?: number;
  outputTokens?: number;
  totalTokens?: number;
  success?: boolean;
  errorMessage?: string;
}

export interface UsageTotals {
  apiCalls: number;
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  successCount: number;
  failureCount: number;
}

export interface UsageProviderSummary extends UsageTotals {
  provider: UsageProvider;
  operations: Record<string, UsageTotals>;
}

export interface UsageSummary {
  generatedAt: string;
  sessionStartedAt: string;
  providers: {
    cohere: UsageProviderSummary;
    groq: UsageProviderSummary;
  };
  recentEvents: UsageEventRow[];
  limits: {
    cohere: {
      trialApiCallsPerMonth: number;
      note: string;
    };
    groq: {
      model: string;
      tokensPerMinute: number;
      note: string;
    };
  };
  index: {
    totalChunks: number;
    embeddedChunks: number;
    missingEmbeddings: number;
  };
  lastMinute: {
    cohereInputTokens: number;
    groqTotalTokens: number;
  };
}

export interface UsageEventRow {
  id: number;
  provider: UsageProvider;
  operation: UsageOperation;
  apiCalls: number;
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  success: boolean;
  errorMessage: string | null;
  createdAt: string;
}

const sessionStartedAt = new Date().toISOString();

const insertEvent = db.prepare(`
  INSERT INTO usage_events (
    provider, operation, api_calls, input_tokens, output_tokens, total_tokens, success, error_message
  ) VALUES (
    @provider, @operation, @api_calls, @input_tokens, @output_tokens, @total_tokens, @success, @error_message
  )
`);

const emptyTotals = (): UsageTotals => ({
  apiCalls: 0,
  inputTokens: 0,
  outputTokens: 0,
  totalTokens: 0,
  successCount: 0,
  failureCount: 0,
});

function addTokenTotals(
  target: UsageTotals,
  row: {
    api_calls: number;
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
  },
): void {
  target.apiCalls += row.api_calls;
  target.inputTokens += row.input_tokens;
  target.outputTokens += row.output_tokens;
  target.totalTokens += row.total_tokens;
}

export function recordUsageEvent(event: UsageEventInput): void {
  const inputTokens = event.inputTokens ?? 0;
  const outputTokens = event.outputTokens ?? 0;
  insertEvent.run({
    provider: event.provider,
    operation: event.operation,
    api_calls: event.apiCalls ?? 1,
    input_tokens: inputTokens,
    output_tokens: outputTokens,
    total_tokens: event.totalTokens ?? inputTokens + outputTokens,
    success: event.success === false ? 0 : 1,
    error_message: event.errorMessage ?? null,
  });
}

export function getUsageSummary(limit = 40): UsageSummary {
  const rows = db
    .prepare(
      `SELECT provider, operation,
              SUM(api_calls) as api_calls,
              SUM(input_tokens) as input_tokens,
              SUM(output_tokens) as output_tokens,
              SUM(total_tokens) as total_tokens,
              SUM(CASE WHEN success = 1 THEN 1 ELSE 0 END) as success_count,
              SUM(CASE WHEN success = 0 THEN 1 ELSE 0 END) as failure_count
       FROM usage_events
       GROUP BY provider, operation`,
    )
    .all() as {
    provider: UsageProvider;
    operation: string;
    api_calls: number;
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
    success_count: number;
    failure_count: number;
  }[];

  const cohere: UsageProviderSummary = {
    provider: "cohere",
    ...emptyTotals(),
    operations: {},
  };
  const groq: UsageProviderSummary = {
    provider: "groq",
    ...emptyTotals(),
    operations: {},
  };

  for (const row of rows) {
    const bucket = row.provider === "groq" ? groq : cohere;
    const opTotals: UsageTotals = {
      apiCalls: row.api_calls,
      inputTokens: row.input_tokens,
      outputTokens: row.output_tokens,
      totalTokens: row.total_tokens,
      successCount: row.success_count,
      failureCount: row.failure_count,
    };
    bucket.operations[row.operation] = opTotals;
    addTokenTotals(bucket, row);
    bucket.successCount += row.success_count;
    bucket.failureCount += row.failure_count;
  }

  const recentEvents = db
    .prepare(
      `SELECT id, provider, operation, api_calls, input_tokens, output_tokens, total_tokens,
              success, error_message, created_at
       FROM usage_events
       ORDER BY id DESC
       LIMIT ?`,
    )
    .all(limit) as {
    id: number;
    provider: UsageProvider;
    operation: UsageOperation;
    api_calls: number;
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
    success: number;
    error_message: string | null;
    created_at: string;
  }[];

  const indexRow = db
    .prepare(
      `SELECT
         (SELECT COUNT(*) FROM chunks) as total_chunks,
         (SELECT COUNT(*) FROM embeddings) as embedded_chunks`,
    )
    .get() as { total_chunks: number; embedded_chunks: number };

  const lastMinute = db
    .prepare(
      `SELECT provider,
              SUM(input_tokens) as input_tokens,
              SUM(total_tokens) as total_tokens
       FROM usage_events
       WHERE datetime(created_at) >= datetime('now', '-1 minute')
       GROUP BY provider`,
    )
    .all() as { provider: UsageProvider; input_tokens: number; total_tokens: number }[];

  const cohereMinute = lastMinute.find((r) => r.provider === "cohere");
  const groqMinute = lastMinute.find((r) => r.provider === "groq");

  return {
    generatedAt: new Date().toISOString(),
    sessionStartedAt,
    providers: { cohere, groq },
    recentEvents: recentEvents.map((row) => ({
      id: row.id,
      provider: row.provider,
      operation: row.operation,
      apiCalls: row.api_calls,
      inputTokens: row.input_tokens,
      outputTokens: row.output_tokens,
      totalTokens: row.total_tokens,
      success: row.success === 1,
      errorMessage: row.error_message,
      createdAt: row.created_at,
    })),
    limits: {
      cohere: {
        trialApiCallsPerMonth: 1000,
        note: "Trial keys cap API calls per month; each embed batch counts as one call.",
      },
      groq: {
        model: "llama-3.1-8b-instant",
        tokensPerMinute: 6000,
        note: "On-demand tier TPM limit; chat answers count prompt + completion tokens.",
      },
    },
    index: {
      totalChunks: indexRow.total_chunks,
      embeddedChunks: indexRow.embedded_chunks,
      missingEmbeddings: Math.max(0, indexRow.total_chunks - indexRow.embedded_chunks),
    },
    lastMinute: {
      cohereInputTokens: cohereMinute?.input_tokens ?? 0,
      groqTotalTokens: groqMinute?.total_tokens ?? 0,
    },
  };
}
