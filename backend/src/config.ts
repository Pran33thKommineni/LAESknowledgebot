import fs from "fs";
import path from "path";
import dotenv from "dotenv";

// Load .env: try backend/.env from multiple possible cwds so sync works from any run directory
const candidates = [
  path.join(__dirname, "..", ".env"),
  path.join(process.cwd(), ".env"),
  path.join(process.cwd(), "backend", ".env"),
];
for (const p of candidates) {
  if (fs.existsSync(p)) {
    dotenv.config({ path: p });
    break;
  }
}

function cleanApiKey(val: string): string {
  return val
    .trim()
    .replace(/^["']|["']$/g, "")
    .replace(/\s+/g, "")
    .replace(/[\r\n]+/g, "");
}

export const config = {
  port: Number(process.env.PORT) || 4000,
  cohereApiKey: cleanApiKey(process.env.COHERE_API_KEY || process.env.OPENAI_API_KEY || ""),
  groqApiKey: cleanApiKey(process.env.GROQ_API_KEY || ""),
  onedriveRootFolderId: (process.env.ONEDRIVE_ROOT_FOLDER_ID || "").trim(),
  msTenantId: (process.env.MS_TENANT_ID || "").trim(),
  msClientId: (process.env.MS_CLIENT_ID || "").trim(),
  msClientSecret: (process.env.MS_CLIENT_SECRET || "").trim(),
  // Auto-detect LAES folder from common local names if not explicitly set.
  localLaesFolder: (() => {
    const env = (process.env.LOCAL_LAES_FOLDER || "").trim();
    if (env && fs.existsSync(env)) return path.resolve(env);
    const projectRoot = path.resolve(__dirname, "..", "..");
    try {
      const entries = fs.readdirSync(projectRoot, { withFileTypes: true });
      const localDir = entries.find(
        (e) =>
          e.isDirectory() &&
          (e.name.toLowerCase().includes("laes") || e.name.toLowerCase().includes("onedrive"))
      );
      if (localDir) return path.join(projectRoot, localDir.name);
    } catch (_) {}
    return path.join(projectRoot, "LAES FOLDER");
  })(),
  dbPath: (process.env.DB_PATH || "data/laes-knowledge.db").trim(),
  /** If > 0, retrieval drops chunks below this cosine similarity (reduces irrelevant context). */
  minRetrievalSimilarity: (() => {
    const raw = (process.env.MIN_RETRIEVAL_SIMILARITY || "").trim();
    if (!raw) return 0;
    const n = Number(raw);
    return Number.isFinite(n) && n > 0 ? n : 0;
  })(),
};

if (!config.cohereApiKey) {
  // eslint-disable-next-line no-console
  console.warn("COHERE_API_KEY not set; embeddings will fail. Add it for sync/search.");
} else {
  // eslint-disable-next-line no-console
  console.log(`Cohere key loaded (length ${config.cohereApiKey.length}) — from ${process.env.COHERE_API_KEY ? "COHERE_API_KEY" : "OPENAI_API_KEY"}`);
}
if (!config.groqApiKey) {
  // eslint-disable-next-line no-console
  console.warn("GROQ_API_KEY not set; chat answers will fail. Add it for QA.");
} else if (!config.groqApiKey.startsWith("gsk_")) {
  // eslint-disable-next-line no-console
  console.warn(
    "GROQ_API_KEY does not look valid (should start with gsk_). Get a key at https://console.groq.com"
  );
}
if (!config.localLaesFolder) {
  // eslint-disable-next-line no-console
  console.warn("No LOCAL_LAES_FOLDER set; indexing will fail until configured.");
}

