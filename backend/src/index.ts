import express from "express";
import cors from "cors";
import path from "path";
import { json } from "express";
import { config } from "./config";
import { SyncService } from "./syncService";
import { answerQuestion } from "./qaService";
import { getEquipmentById, getEquipmentStats, listEquipment } from "./equipmentService";
import { getCatalogProduct } from "./equipmentKnowledgeService";
import { getUsageSummary } from "./usageService";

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
    docs: "Use the frontend (Vite) URL to open the app. API: GET /health, GET /api/usage, GET /api/equipment, GET /api/equipment/product/:id, POST /admin/reindex, POST /api/ask",
  });
});

app.get("/health", (_req, res) => {
  res.json({ status: "ok" });
});

app.get("/api/usage", (_req, res) => {
  try {
    res.json(getUsageSummary());
  } catch (err: any) {
    console.error("Usage summary failed", err);
    res.status(500).json({ error: err.message ?? "Usage summary failed" });
  }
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

app.get("/api/equipment/stats", (_req, res) => {
  try {
    res.json(getEquipmentStats());
  } catch (err: any) {
    console.error("Equipment stats failed", err);
    res.status(500).json({ error: err.message ?? "Equipment stats failed" });
  }
});

app.get("/api/equipment/product/:productId", (req, res) => {
  try {
    const product = getCatalogProduct(req.params.productId);
    if (!product) {
      return res.status(404).json({ error: "Product not found" });
    }
    return res.json(product);
  } catch (err: any) {
    console.error("Equipment product failed", err);
    return res.status(500).json({ error: err.message ?? "Equipment product failed" });
  }
});

app.post("/admin/fetch-manuals", async (_req, res) => {
  try {
    const { spawn } = await import("child_process");
    const script = path.join(__dirname, "..", "scripts", "fetchEquipmentManuals.js");
    const child = spawn("node", [script], { detached: true, stdio: "ignore" });
    child.unref();
    res.json({ ok: true, message: "Manual fetch started in background. Check Equipment Manuals/manifest.json." });
  } catch (err: any) {
    res.status(500).json({ ok: false, error: err.message ?? "Failed to start manual fetch" });
  }
});

app.get("/api/equipment", (_req, res) => {
  try {
    res.json({ equipment: listEquipment() });
  } catch (err: any) {
    console.error("Equipment list failed", err);
    res.status(500).json({ error: err.message ?? "Equipment list failed" });
  }
});

app.get("/api/equipment/:id", (req, res) => {
  try {
    const detail = getEquipmentById(req.params.id);
    if (!detail) {
      return res.status(404).json({ error: "Equipment not found" });
    }
    return res.json(detail);
  } catch (err: any) {
    console.error("Equipment detail failed", err);
    return res.status(500).json({ error: err.message ?? "Equipment detail failed" });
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
    (r) =>
      console.log(
        `Local index ready: ${r.documentsSynced} documents scanned, ${r.ghostsRemoved} ghost document(s) purged.`,
      ),
    (err) => console.error("Local index failed:", err?.message ?? err)
  );
});


