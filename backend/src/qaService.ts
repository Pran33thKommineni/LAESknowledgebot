import { config } from "./config";
import { Answer } from "./types";
import { semanticSearch } from "./embeddingService";

export async function answerQuestion(question: string): Promise<Answer> {
  const matches = await semanticSearch(question, 4);

  const contextBlocks = matches
    .map(
      (m, idx) =>
        `Source ${idx + 1} - ${m.documentName} (${m.webUrl}):\n${m.snippet}`,
    )
    .join("\n\n");

  const systemPrompt =
    "You are a helpful assistant for Expressive Technology Studios (ETS). " +
    "You answer questions using ONLY the provided ETS documentation (procedures, equipment, lab manager guides, Asset Tiger, BARCO projector, editing bays, studio rental, etc.). " +
    "Keep answers short and easy to scan. Use this format unless the user asks for detail: " +
    "1) Quick answer (1 sentence). " +
    "2) Steps (3-5 bullets max). " +
    "3) Safety note only if relevant (1 bullet). " +
    "4) If uncertain, say what to confirm. " +
    "Do not exceed 140 words unless the user explicitly asks for a full walkthrough. " +
    "Avoid repeating the same source information. " +
    "Cite which document or procedure you used. " +
    "If the provided sources do not contain the answer, say you do not know rather than guessing.";

  const userPrompt = `Question:\n${question}\n\nSources (ETS documents):\n${contextBlocks}\n\nAnswer based only on these sources. Be specific and mention document names when relevant.`;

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
  if (!res.ok) {
    const err = await res.text();
    throw new Error(`Groq chat failed: ${res.status} ${err}`);
  }
  const completion = (await res.json()) as { choices?: { message?: { content?: string } }[] };
  const text = completion.choices?.[0]?.message?.content ?? "";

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

