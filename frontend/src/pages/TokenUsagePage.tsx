import { useCallback, useEffect, useState } from "react";
import { fetchUsageSummary, type UsageSummary } from "../api";

function formatNumber(n: number): string {
  return n.toLocaleString();
}

function formatOperation(op: string): string {
  return op.replace(/_/g, " ");
}

function pct(used: number, limit: number): number {
  if (limit <= 0) return 0;
  return Math.min(100, Math.round((used / limit) * 100));
}

export function TokenUsagePage() {
  const [usage, setUsage] = useState<UsageSummary | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setError(null);
    try {
      const data = await fetchUsageSummary();
      setUsage(data);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to load usage");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
    const timer = window.setInterval(() => {
      void load();
    }, 12_000);
    return () => window.clearInterval(timer);
  }, [load]);

  const cohere = usage?.providers.cohere;
  const groq = usage?.providers.groq;
  const cohereTrialPct = usage
    ? pct(cohere?.apiCalls ?? 0, usage.limits.cohere.trialApiCallsPerMonth)
    : 0;
  const groqMinutePct = usage
    ? pct(usage.lastMinute.groqTotalTokens, usage.limits.groq.tokensPerMinute)
    : 0;

  return (
    <main className="usage-layout">
      <section className="usage-intro">
        <div>
          <h2>Token & API Usage</h2>
          <p>
            Live counters for Cohere embeddings and Groq chat completions. Counts persist in the
            local SQLite database across server restarts.
          </p>
        </div>
        <button type="button" className="usage-refresh-btn" onClick={() => void load()} disabled={loading}>
          {loading ? "Refreshing…" : "Refresh"}
        </button>
      </section>

      {error && <p className="error-text usage-status">{error}</p>}
      {loading && !usage && <p className="usage-status">Loading usage…</p>}

      {usage && (
        <>
          <section className="usage-grid" aria-label="Provider summaries">
            <article className="usage-card">
              <header>
                <h3>Cohere Embeddings</h3>
                <span className="usage-model">embed-english-v3.0</span>
              </header>
              <dl className="usage-stats">
                <div>
                  <dt>API calls</dt>
                  <dd>{formatNumber(cohere?.apiCalls ?? 0)}</dd>
                </div>
                <div>
                  <dt>Input tokens</dt>
                  <dd>{formatNumber(cohere?.inputTokens ?? 0)}</dd>
                </div>
                <div>
                  <dt>Failures</dt>
                  <dd>{formatNumber(cohere?.failureCount ?? 0)}</dd>
                </div>
                <div>
                  <dt>Keyword fallbacks</dt>
                  <dd>
                    {formatNumber(cohere?.operations.keyword_fallback?.successCount ?? 0)}
                  </dd>
                </div>
              </dl>
              <div className="usage-meter">
                <div className="usage-meter-label">
                  Trial API calls (est. monthly cap {usage.limits.cohere.trialApiCallsPerMonth})
                </div>
                <div className="usage-meter-track">
                  <div
                    className={`usage-meter-fill ${cohereTrialPct >= 90 ? "danger" : cohereTrialPct >= 70 ? "warn" : ""}`}
                    style={{ width: `${cohereTrialPct}%` }}
                  />
                </div>
                <p className="usage-note">{usage.limits.cohere.note}</p>
              </div>
            </article>

            <article className="usage-card">
              <header>
                <h3>Groq LLM</h3>
                <span className="usage-model">{usage.limits.groq.model}</span>
              </header>
              <dl className="usage-stats">
                <div>
                  <dt>Chat requests</dt>
                  <dd>{formatNumber(groq?.apiCalls ?? 0)}</dd>
                </div>
                <div>
                  <dt>Prompt tokens</dt>
                  <dd>{formatNumber(groq?.inputTokens ?? 0)}</dd>
                </div>
                <div>
                  <dt>Completion tokens</dt>
                  <dd>{formatNumber(groq?.outputTokens ?? 0)}</dd>
                </div>
                <div>
                  <dt>Total tokens</dt>
                  <dd>{formatNumber(groq?.totalTokens ?? 0)}</dd>
                </div>
              </dl>
              <div className="usage-meter">
                <div className="usage-meter-label">
                  Last minute TPM ({formatNumber(usage.lastMinute.groqTotalTokens)} /{" "}
                  {formatNumber(usage.limits.groq.tokensPerMinute)})
                </div>
                <div className="usage-meter-track">
                  <div
                    className={`usage-meter-fill ${groqMinutePct >= 90 ? "danger" : groqMinutePct >= 70 ? "warn" : ""}`}
                    style={{ width: `${groqMinutePct}%` }}
                  />
                </div>
                <p className="usage-note">{usage.limits.groq.note}</p>
              </div>
            </article>

            <article className="usage-card usage-card-wide">
              <header>
                <h3>Index Coverage</h3>
              </header>
              <dl className="usage-stats usage-stats-3">
                <div>
                  <dt>Total chunks</dt>
                  <dd>{formatNumber(usage.index.totalChunks)}</dd>
                </div>
                <div>
                  <dt>Embedded</dt>
                  <dd>{formatNumber(usage.index.embeddedChunks)}</dd>
                </div>
                <div>
                  <dt>Missing embeddings</dt>
                  <dd>{formatNumber(usage.index.missingEmbeddings)}</dd>
                </div>
              </dl>
              <p className="usage-note">
                Missing embeddings usually mean Cohere quota was hit during reindex. Run{" "}
                <code>POST /admin/reindex</code> after upgrading the key.
              </p>
            </article>
          </section>

          <section className="usage-events">
            <h3>Recent API events</h3>
            {usage.recentEvents.length === 0 ? (
              <p className="usage-empty">No tracked calls yet. Ask a question in LAES-KB to populate.</p>
            ) : (
              <div className="usage-table-wrap">
                <table className="usage-table">
                  <thead>
                    <tr>
                      <th>Time</th>
                      <th>Provider</th>
                      <th>Operation</th>
                      <th>Tokens</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {usage.recentEvents.map((event) => (
                      <tr key={event.id} className={event.success ? "" : "usage-row-fail"}>
                        <td>{event.createdAt}</td>
                        <td>{event.provider}</td>
                        <td>{formatOperation(event.operation)}</td>
                        <td>
                          {event.inputTokens > 0 || event.outputTokens > 0
                            ? `${formatNumber(event.inputTokens)} in / ${formatNumber(event.outputTokens)} out`
                            : "—"}
                        </td>
                        <td>{event.success ? "ok" : event.errorMessage ?? "failed"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            <p className="usage-meta">
              Session started {usage.sessionStartedAt}. Last updated {usage.generatedAt}.
            </p>
          </section>
        </>
      )}
    </main>
  );
}
