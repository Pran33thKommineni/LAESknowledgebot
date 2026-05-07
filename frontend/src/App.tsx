import { useState } from "react";
import type { FormEvent } from "react";
import "./App.css";

interface AnswerSource {
  documentId: string;
  documentName: string;
  webUrl: string;
  snippet: string;
}

interface Answer {
  text: string;
  sources: AnswerSource[];
}

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  answer?: Answer;
}

// In dev, use same origin so Vite proxy forwards /api and /admin to the backend
const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

function renderStyledAnswer(content: string) {
  const lines = content
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);

  return lines.map((line, idx) => {
    if (/^\d+\.\s+/.test(line)) {
      return (
        <p key={`line-${idx}`} className="answer-step">
          {line}
        </p>
      );
    }
    if (/^[-*•]\s+/.test(line)) {
      return (
        <p key={`line-${idx}`} className="answer-bullet">
          {line.replace(/^[-*•]\s+/, "")}
        </p>
      );
    }
    if (line.endsWith(":") && line.length < 40) {
      return (
        <p key={`line-${idx}`} className="answer-section-title">
          {line}
        </p>
      );
    }
    return (
      <p key={`line-${idx}`} className="answer-paragraph">
        {line}
      </p>
    );
  });
}

const SUGGESTED_QUESTIONS = [
  "How do I check out or check in equipment in Asset Tiger?",
  "What are the lab manager check-out and check-in procedures?",
  "How do I use or power the BARCO projector?",
  "How do I record audio in ETS or use the spatial audio editing bay?",
  "What is the procedure for studio space rental or visiting groups?",
  "How do I use DaVinci Resolve or prepare media for the BARCO?",
];

function truncateSnippet(text: string, maxLen = 220): string {
  const t = text.replace(/\s+/g, " ").trim();
  if (t.length <= maxLen) return t;
  return `${t.slice(0, maxLen)}…`;
}

function App() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runAsk = async (trimmed: string) => {
    if (!trimmed || loading) return;

    setError(null);
    setLoading(true);

    const userMessage: Message = {
      id: crypto.randomUUID(),
      role: "user",
      content: trimmed,
    };
    setMessages((prev) => [...prev, userMessage]);

    try {
      const res = await fetch(`${API_BASE}/api/ask`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ question: trimmed }),
      });

      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error((body as { error?: string }).error || "Request failed");
      }

      const answer = (await res.json()) as Answer;

      const assistantMessage: Message = {
        id: crypto.randomUUID(),
        role: "assistant",
        content: answer.text,
        answer,
      };
      setMessages((prev) => [...prev, assistantMessage]);
    } catch (err: unknown) {
      const message = err instanceof Error ? err.message : "Something went wrong";
      setError(message);
    } finally {
      setLoading(false);
    }
  };

  const submitQuestion = (e: FormEvent) => {
    e.preventDefault();
    const trimmed = question.trim();
    if (!trimmed) return;
    setQuestion("");
    void runAsk(trimmed);
  };

  return (
    <div className="app-root">
      <header className="app-header">
        <div>
          <h1>Expressive Technology Studios (ETS) Bot</h1>
          <p className="subtitle">
            Ask about ETS procedures, equipment checkout, lab guides, BARCO projector, editing bays, and studio docs. Answers come from the project folder.
          </p>
        </div>
      </header>

      <main className="chat-layout">
        <section className="chat-window">
          {messages.length === 0 && (
            <div className="empty-state">
              <h2>Try asking:</h2>
              <ul className="suggestion-list">
                {SUGGESTED_QUESTIONS.map((s) => (
                  <li key={s}>
                    <button
                      type="button"
                      className="suggestion-btn"
                      disabled={loading}
                      onClick={() => void runAsk(s)}
                    >
                      {s}
                    </button>
                  </li>
                ))}
              </ul>
            </div>
          )}
          {messages.map((m) => (
            <div key={m.id} className={`message ${m.role}`}>
              <div className="message-role">{m.role === "user" ? "You" : "LAES-KB"}</div>
              {m.role === "assistant" ? (
                <>
                  <div className="answer-panel">{renderStyledAnswer(m.content)}</div>
                  {m.answer && m.answer.sources.length > 0 && (
                    <div className="sources-panel" aria-label="Sources used">
                      <div className="sources-title">Sources</div>
                      <ol className="sources-list">
                        {m.answer.sources.map((src, idx) => (
                          <li key={`${src.documentId}-${idx}`}>
                            <div className="source-name">{src.documentName}</div>
                            <div className="source-path" title={src.webUrl}>
                              {src.webUrl}
                            </div>
                            <blockquote className="source-snippet">
                              {truncateSnippet(src.snippet)}
                            </blockquote>
                          </li>
                        ))}
                      </ol>
                    </div>
                  )}
                </>
              ) : (
                <div className="message-content">{m.content}</div>
              )}
            </div>
          ))}
        </section>

        <section className="input-panel">
          <form onSubmit={submitQuestion} className="question-form">
            <textarea
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask about ETS procedures, equipment, lab guides, or studio docs…"
              rows={3}
            />
            <div className="form-footer">
              {error && <span className="error-text">{error}</span>}
              <button type="submit" disabled={loading}>
                {loading ? "Thinking…" : "Ask"}
              </button>
            </div>
          </form>
        </section>
      </main>
    </div>
  );
}

export default App;
