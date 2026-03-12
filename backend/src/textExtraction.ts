import path from "path";
import mammoth from "mammoth";
const pdfParse = require("pdf-parse");

export async function extractTextFromBuffer(buffer: Buffer, filePath: string): Promise<string> {
  const ext = path.extname(filePath).toLowerCase();
  try {
    if (ext === ".docx") {
      const result = await mammoth.extractRawText({ buffer });
      return String(result.value || "");
    }
    if (ext === ".pdf") {
      const result = await pdfParse(buffer);
      return String((result as { text?: unknown }).text ?? "");
    }
    return String(buffer.toString("utf8"));
  } catch {
    return "";
  }
}

export function chunkText(
  text: string,
  maxChars = 1500,
  overlap = 200,
): { chunks: string[] } {
  const cleaned = text.replace(/\r\n/g, "\n");
  const chunks: string[] = [];

  let start = 0;
  while (start < cleaned.length) {
    const end = Math.min(start + maxChars, cleaned.length);
    chunks.push(cleaned.slice(start, end));
    if (end === cleaned.length) break;
    start = end - overlap;
    if (start < 0) start = 0;
  }

  return { chunks };
}

