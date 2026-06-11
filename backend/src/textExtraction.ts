import path from "path";
import mammoth from "mammoth";
// pdf-parse v2 exports a PDFParse class instead of the old function default.
const { PDFParse } = require("pdf-parse") as {
  PDFParse: new (opts: { data: Buffer }) => {
    getText: () => Promise<{ text?: string }>;
    destroy?: () => Promise<void> | void;
  };
};
// officeparser handles .pptx and .xlsx. parseOffice returns a rich result
// object whose plain text is obtained via .toText().
const { parseOffice } = require("officeparser") as {
  parseOffice: (
    input: Buffer | string,
    config?: unknown,
  ) => Promise<{ toText?: () => string; content?: string } | string>;
};

export async function extractTextFromBuffer(buffer: Buffer, filePath: string): Promise<string> {
  const ext = path.extname(filePath).toLowerCase();
  try {
    if (ext === ".docx") {
      const result = await mammoth.extractRawText({ buffer });
      return String(result.value || "");
    }
    if (ext === ".pdf") {
      const parser = new PDFParse({ data: buffer });
      try {
        const result = await parser.getText();
        return String(result?.text ?? "");
      } finally {
        try {
          await parser.destroy?.();
        } catch {
          // best effort cleanup
        }
      }
    }
    if (ext === ".pptx" || ext === ".xlsx") {
      const result = await parseOffice(buffer);
      if (typeof result === "string") return result;
      if (result && typeof result === "object") {
        if (typeof result.toText === "function") return String(result.toText() ?? "");
        if (typeof result.content === "string") return result.content;
      }
      return "";
    }
    return String(buffer.toString("utf8"));
  } catch (err) {
    // eslint-disable-next-line no-console
    console.warn(`textExtraction: failed to parse ${filePath}:`, (err as Error)?.message ?? err);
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

