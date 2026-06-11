import path from "path";
import { config } from "./config";
import { Answer } from "./types";
import { semanticSearch } from "./embeddingService";
import { recordUsageEvent } from "./usageService";

const RETRIEVAL_TOP_K = 6;

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

// Folder names carry semantic meaning ("Genie Scissor Lift", "BARCO Projector").
// After the LAES folder was flattened, many docs sit at the root with no folder
// context, so we still try to derive a useful label from whichever path we have.
function folderLabelFor(webUrl: string): string {
  if (!webUrl) return "";
  const dir = path.dirname(webUrl);
  const root = path.resolve(__dirname, "..", "..");
  const rel = path.relative(root, dir);
  if (!rel || rel.startsWith("..") || rel === ".") return "";
  // Drop the top-level "LAES FOLDER" prefix if present; keep the rest as a / path.
  const parts = rel.split(path.sep).filter((p) => p && p.toLowerCase() !== "laes folder");
  return parts.join(" / ");
}

async function callGroq(
  systemPrompt: string,
  userPrompt: string,
  attempt = 0,
): Promise<string> {
  const res = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: {
      Authorization: `Bearer ${config.groqApiKey}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      model: "llama-3.1-8b-instant",
      messages: [
        { role: "system", content: systemPrompt },
        { role: "user", content: userPrompt },
      ],
    }),
  });

  if (res.ok) {
    const completion = (await res.json()) as {
      choices?: { message?: { content?: string } }[];
      usage?: {
        prompt_tokens?: number;
        completion_tokens?: number;
        total_tokens?: number;
      };
    };
    const usage = completion.usage;
    recordUsageEvent({
      provider: "groq",
      operation: "chat_completion",
      apiCalls: 1,
      inputTokens: usage?.prompt_tokens ?? 0,
      outputTokens: usage?.completion_tokens ?? 0,
      totalTokens: usage?.total_tokens ?? 0,
      success: true,
    });
    return completion.choices?.[0]?.message?.content ?? "";
  }

  const err = await res.text();
  recordUsageEvent({
    provider: "groq",
    operation: "chat_completion",
    apiCalls: 1,
    success: false,
    errorMessage: `HTTP ${res.status}`,
  });

  // Honor Groq's 429 retry hint. The free-tier TPM cap on llama-3.1-8b-instant
  // is easy to hit during burst suites; without this every burst becomes a 500.
  if (res.status === 429 && attempt < 5) {
    const retryAfterHeader = res.headers.get("retry-after");
    const retryAfterMs = retryAfterHeader ? Number(retryAfterHeader) * 1000 : 0;
    const hint = /Please try again in ([0-9.]+)s/i.exec(err);
    const hintMs = hint ? Math.ceil(parseFloat(hint[1]) * 1000) : 0;
    const backoffMs = Math.max(
      hintMs + 750,
      retryAfterMs,
      Math.min(15_000, 1000 * 2 ** attempt),
    );
    // eslint-disable-next-line no-console
    console.warn(`Groq 429 (attempt ${attempt + 1}); waiting ${backoffMs}ms`);
    await sleep(backoffMs);
    return callGroq(systemPrompt, userPrompt, attempt + 1);
  }

  throw new Error(`Groq chat failed: ${res.status} ${err}`);
}

export async function answerQuestion(question: string): Promise<Answer> {
  const matches = await semanticSearch(
    question,
    RETRIEVAL_TOP_K,
    config.minRetrievalSimilarity,
  );

  if (matches.length === 0) {
    return {
      text:
        "I do not have any indexed ETS documents that match this question yet, or nothing in the index scored high enough to trust. " +
        "Confirm that `LOCAL_LAES_FOLDER` points at your synced project folder, run a reindex (`POST /admin/reindex`), and try again. " +
        "If the topic is safety-critical (Genie Scissor Lift, Motion Capture, F.R.I.D.A, Theatrical Lighting, BARCO rigging/power), check with studio staff before acting.",
      sources: [],
    };
  }

  const contextBlocks = matches
    .map((m, idx) => {
      const folder = folderLabelFor(m.webUrl);
      const header = folder
        ? `Source ${idx + 1} - ${m.documentName} [folder: ${folder}]`
        : `Source ${idx + 1} - ${m.documentName}`;
      return `${header}\n${m.snippet}`;
    })
    .join("\n\n");

  const systemPrompt =
    "You are a helpful assistant for Expressive Technology Studios (ETS). " +
    "You answer questions using ONLY the provided ETS documentation (procedures, equipment, lab manager guides, BARCO projector, editing bays, studio rental, etc.). " +
    "Each Source block lists a document name and (when available) the folder it lives in; treat the folder label as a hint about the topic. " +
    "Keep answers short and easy to scan. Use this format unless the user asks for detail: " +
    "1) Quick answer (1 sentence). " +
    "2) Steps (3-5 bullets max). " +
    "3) Safety note only if relevant (1 bullet). " +
    "4) If uncertain, say what to confirm. " +
    "Do not exceed 140 words unless the user explicitly asks for a full walkthrough. " +
    "Avoid repeating the same source information. " +
    "Cite which document or procedure you used. " +
    "If the sources contain partial information, share what you can and clearly mark what is missing. " +
    "Only say you do not know when the sources truly do not address the topic. " +
    "For Genie Scissor Lift, Motion Capture, F.R.I.D.A, Theatrical Lighting System, or BARCO projector work: remind the user to follow studio safety rules, use certified/authorized workflows where required, and escalate to staff when unsure.";

  const userPrompt = `Question:\n${question}\n\nSources (ETS documents):\n${contextBlocks}\n\nAnswer based only on these sources. Be specific and mention document names (and folder labels when they clarify which system) when relevant.`;

  const text = await callGroq(systemPrompt, userPrompt);

  return {
    text,
    sources: matches.map((m) => ({
      documentId: m.documentId,
      documentName: m.documentName,
      webUrl: m.webUrl,
      snippet: m.snippet,
    })),
  };
}

