import express from "express";
import cors from "cors";
import { json } from "express";
import { config } from "./config";
import { SyncService } from "./syncService";
import { answerQuestion } from "./qaService";

const app = express();
app.use(
  cors({
    origin: (origin, cb) => {
      if (!origin || /^https?:\/\/localhost(:\d+)?$/.test(origin)) {
        cb(null, true);
        return;
      }
      cb(null, true);
    },
  }),
);
app.use(json());

app.get("/", (_req, res) => {
  res.json({
    name: "LAES Knowledge Bot API",
    docs: "Use the frontend (Vite) URL to open the app. API: GET /health, POST /admin/reindex, POST /api/ask",
  });
});

app.get("/health", (_req, res) => {
  res.json({ status: "ok" });
});

app.post("/admin/reindex", async (_req, res) => {
  try {
    const syncService = new SyncService();
    const result = await syncService.indexLocalFolder();
    res.json({ ok: true, ...result });
  } catch (err: any) {
    // eslint-disable-next-line no-console
    console.error("Reindex failed", err);
    res.status(500).json({ ok: false, error: err.message ?? "Reindex failed" });
  }
});

app.post("/api/ask", async (req, res) => {
  try {
    const { question } = req.body as { question?: string };
    if (!question || !question.trim()) {
      return res.status(400).json({ error: "Question is required" });
    }
    const answer = await answerQuestion(question);
    return res.json(answer);
  } catch (err: any) {
    // eslint-disable-next-line no-console
    console.error("QA failed", err);
    return res.status(500).json({ error: err.message ?? "QA failed" });
  }
});

app.listen(config.port, () => {
  // eslint-disable-next-line no-console
  console.log(`Backend listening on port ${config.port}`);
  // Build local LAES index at startup (incremental by file mtime).
  const syncService = new SyncService();
  syncService.indexLocalFolder().then(
    (r) => console.log(`Local index ready: ${r.documentsSynced} documents scanned.`),
    (err) => console.error("Local index failed:", err?.message ?? err)
  );
});


