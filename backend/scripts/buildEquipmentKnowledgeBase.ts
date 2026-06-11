/**
 * Build equipment_knowledge_base.jsonl from catalog CSV + manual_url scraping.
 *
 * Usage:
 *   npx ts-node scripts/buildEquipmentKnowledgeBase.ts \
 *     --catalog /path/to/equipment_catalog_index.csv \
 *     --existing /path/to/equipment_knowledge_base.jsonl \
 *     --out /path/to/equipment_knowledge_base.jsonl \
 *     --report data/scrape_report.json
 *
 * Flags: --limit N, --product-id asset_xxx, --dry-run, --force
 */
import fs from "fs";
import path from "path";
import * as cheerio from "cheerio";
import { chunkText, extractTextFromBuffer } from "../src/textExtraction";

const PROJECT_ROOT = path.resolve(__dirname, "..", "..");
const MANUALS_ROOT = path.join(PROJECT_ROOT, "LAES FOLDER", "Equipment Manuals");
const MANIFEST_PATH = path.join(MANUALS_ROOT, "manifest.json");

const USER_AGENT =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36";

const MIN_MANUAL_CHARS = 500;
const MAX_MANUAL_CHARS = 50_000;
const CHUNK_MAX = 700;
const CHUNK_OVERLAP = 120;
const RATE_LIMIT_MS = 1500;

/** product slug (from inventory) -> curated official sources */
const PRIORITY_MANUALS: {
  id: string;
  label: string;
  urls: string[];
  supportPage: string;
}[] = [
  {
    id: "meta-meta-quest-3",
    label: "Meta Quest 3",
    urls: [
      "https://scontent.fpfo2-1.fna.fbcdn.net/v/t39.8562-6/386330719_831186342036212_3090846158777998057_n.pdf",
    ],
    supportPage: "https://www.meta.com/quest/safety-center/quest-3/",
  },
  {
    id: "sony-mocopi-pro-motion-capture-kit",
    label: "Sony Mocopi Pro",
    urls: [
      "https://helpguide.sony.net/mobile/qm-ss1/v1/en/print.pdf",
      "https://www.sony.com/electronics/support/other-products-motion-capture-systems/qm-ss1/manuals",
    ],
    supportPage:
      "https://www.sony.com/electronics/support/other-products-motion-capture-systems/qm-ss1/manuals",
  },
  {
    id: "canon-5666c002",
    label: "Canon EOS R6",
    urls: ["https://cam.start.canon/en/C004/manual/c004.pdf"],
    supportPage: "https://www.usa.canon.com/support/p/eos-r6",
  },
  {
    id: "dji-mic-mini-receiver-dmmro1-transmitter-dmmto1",
    label: "DJI Mic Mini",
    urls: [
      "https://dl.djicdn.com/downloads/DJI_Mic_Mini/20241120/UM/DJI_Mic_Mini_User_Manual_v1.0_EN.pdf",
    ],
    supportPage: "https://www.dji.com/mic-mini/downloads",
  },
  {
    id: "dji-da100",
    label: "DJI Osmo Mobile",
    urls: [
      "https://dl.djicdn.com/downloads/DJI_Osmo_Mobile_7/20250107/UM/DJI_Osmo_Mobile_7_User_Manual_v1.0_EN.pdf",
      "https://dl.djicdn.com/downloads/DJI_Osmo_Mobile_6/20231115/UM/DJI_Osmo_Mobile_6_User_Manual_v1.0_EN.pdf",
    ],
    supportPage: "https://www.dji.com/osmo-mobile-7/downloads",
  },
  {
    id: "dji-rs-4-pro",
    label: "DJI RS 4 Pro",
    urls: [
      "https://dl.djicdn.com/downloads/DJI_RS_4_Pro/20240409/UM/DJI_RS_4_Pro_User_Manual_v1.0_EN.pdf",
    ],
    supportPage: "https://www.dji.com/rs-4-pro/downloads",
  },
  {
    id: "insta360-insta360-one-rs-1-inch-edition",
    label: "Insta360 ONE RS 1-Inch",
    urls: ["https://onlinemanual.insta360.com/oner/1inch/en-us/faq/qa/operating-manual"],
    supportPage: "https://www.insta360.com/support/supportdetail?name=oner&project_id=32",
  },
  {
    id: "insta360-pro-ii-spherical-vr-360-8k-camera",
    label: "Insta360 Pro II",
    urls: ["https://onlinemanual.insta360.com/pro2/en-us"],
    supportPage: "https://www.insta360.com/support/supportdetail?name=pro2&project_id=21",
  },
  {
    id: "black-magic-design-monitor-3g",
    label: "Blackmagic UltraStudio Monitor 3G",
    urls: [
      "https://documents.blackmagicdesign.com/UserManuals/Blackmagic_UltraStudio_Manual.pdf",
    ],
    supportPage: "https://www.blackmagicdesign.com/support/",
  },
  {
    id: "black-magic-design-n-a",
    label: "Blackmagic Micro Converter SDI to HDMI",
    urls: [
      "https://documents.blackmagicdesign.com/UserManuals/Blackmagic_Micro_Converter_Manual.pdf",
    ],
    supportPage: "https://www.blackmagicdesign.com/support/",
  },
  {
    id: "shure-sm58",
    label: "Shure SM58",
    urls: ["https://downloads.shure.com/english/58.pdf"],
    supportPage: "https://www.shure.com/en-US/products/microphones/sm58",
  },
  {
    id: "focusrite-saffire-pro-40",
    label: "Focusrite Saffire PRO 40",
    urls: [
      "https://fael-downloads-prod.focusrite.com/customer/prod/downloads/saffire_pro_40_user_guide.pdf",
    ],
    supportPage: "https://focusrite.com/downloads",
  },
  {
    id: "motu-828mk3",
    label: "MOTU 828mk3",
    urls: ["https://motu.com/download/828mk3_manual.pdf"],
    supportPage: "https://motu.com/products/audio/828mk3",
  },
];

interface CatalogRow {
  product_id: string;
  product_name: string;
  brand: string;
  model: string;
  category: string;
  unit_count: number;
  asset_tag_ids: string[];
  statuses: string[];
  text_source: string;
  manual_url: string | null;
}

interface KnowledgeChunk {
  id: string;
  product_id: string;
  product_name: string;
  brand: string;
  model: string;
  category: string;
  asset_tag_ids: string[];
  unit_count: number;
  statuses: string[];
  manual_url: string | null;
  text_source: string;
  chunk_index: number;
  chunk_total: number;
  text: string;
}

interface ScrapeReportEntry {
  product_id: string;
  product_name: string;
  status: "ok" | "fallback" | "skipped";
  tier?: string;
  text_source: string;
  char_count: number;
  chunk_count: number;
  error?: string;
}

interface CliArgs {
  catalog: string;
  existing: string;
  out: string;
  report: string;
  limit: number;
  productId: string | null;
  dryRun: boolean;
  force: boolean;
}

function slugify(...parts: string[]): string {
  return parts
    .join(" ")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/(^-|-$)/g, "");
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function parseCsv(content: string): Record<string, string>[] {
  const lines = content.replace(/\r\n/g, "\n").trim().split("\n");
  if (lines.length < 2) return [];

  const headers = parseCsvLine(lines[0]);
  const rows: Record<string, string>[] = [];

  for (let i = 1; i < lines.length; i++) {
    const values = parseCsvLine(lines[i]);
    const row: Record<string, string> = {};
    headers.forEach((h, idx) => {
      row[h] = values[idx] ?? "";
    });
    rows.push(row);
  }
  return rows;
}

function parseCsvLine(line: string): string[] {
  const result: string[] = [];
  let current = "";
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === "," && !inQuotes) {
      result.push(current);
      current = "";
    } else {
      current += ch;
    }
  }
  result.push(current);
  return result;
}

function loadCatalog(filePath: string): CatalogRow[] {
  const content = fs.readFileSync(filePath, "utf8");
  return parseCsv(content).map((row) => ({
    product_id: row.product_id?.trim() ?? "",
    product_name: row.product_name?.trim() ?? "",
    brand: row.brand?.trim() ?? "",
    model: row.model?.trim() ?? "",
    category: row.category?.trim() ?? "",
    unit_count: Number(row.unit_count) || 0,
    asset_tag_ids: (row.asset_tag_ids ?? "")
      .split(";")
      .map((s) => s.trim())
      .filter(Boolean),
    statuses: (row.statuses ?? "")
      .split(";")
      .map((s) => s.trim())
      .filter(Boolean),
    text_source: row.text_source?.trim() ?? "metadata_only",
    manual_url: row.manual_url?.trim() || null,
  }));
}

function loadExistingJsonl(filePath: string): Map<string, KnowledgeChunk[]> {
  const byProduct = new Map<string, KnowledgeChunk[]>();
  if (!fs.existsSync(filePath)) return byProduct;

  const lines = fs.readFileSync(filePath, "utf8").trim().split("\n").filter(Boolean);
  for (const line of lines) {
    const chunk = JSON.parse(line) as KnowledgeChunk;
    if (!byProduct.has(chunk.product_id)) byProduct.set(chunk.product_id, []);
    byProduct.get(chunk.product_id)!.push(chunk);
  }

  for (const chunks of byProduct.values()) {
    chunks.sort((a, b) => a.chunk_index - b.chunk_index);
  }
  return byProduct;
}

function extractAccessories(existingChunks: KnowledgeChunk[] | undefined): string | null {
  if (!existingChunks?.length) return null;
  const combined = existingChunks.map((c) => c.text).join(" ");
  const match = combined.match(/Included accessories:\s*([^.]+(?:\.[^O]|$))/i);
  if (!match) return null;
  return match[1].trim().replace(/\s+/g, " ");
}

function buildMetadataPreamble(row: CatalogRow, accessories: string | null): string {
  const tags = row.asset_tag_ids.join(", ");
  const statuses = row.statuses.join(", ");
  let text = `${row.product_name} — manufactured by ${row.brand}. Model: ${row.model}. Inventory: ${row.unit_count} unit(s) in the LAES equipment inventory, asset tag ID(s): ${tags}. Current status across units: ${statuses}.`;
  if (accessories) {
    text += ` Included accessories: ${accessories}.`;
  }
  if (row.manual_url) {
    text += ` Official manual / support page: ${row.manual_url}`;
  }
  return text;
}

function normalizeText(text: string): string {
  return text.replace(/\r\n/g, "\n").replace(/\n{3,}/g, "\n\n").replace(/[ \t]+/g, " ").trim();
}

function capText(text: string, max = MAX_MANUAL_CHARS): string {
  if (text.length <= max) return text;
  return text.slice(0, max) + "\n\n[truncated]";
}

function isSubstantive(text: string): boolean {
  return normalizeText(text).length >= MIN_MANUAL_CHARS;
}

function isRelevantManual(text: string, brand: string, model: string): boolean {
  const sample = text.slice(0, 8000).toLowerCase();
  const brandNorm = brand.toLowerCase().trim();
  if (brandNorm && brandNorm !== "n/a" && brandNorm.length > 2 && sample.includes(brandNorm)) {
    return true;
  }

  const modelTokens = model
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((t) => t.length >= 3 && t !== "n/a");
  return modelTokens.some((token) => sample.includes(token));
}

async function fetchBuffer(url: string): Promise<Buffer> {
  const res = await fetch(url, {
    headers: { "User-Agent": USER_AGENT },
    redirect: "follow",
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return Buffer.from(await res.arrayBuffer());
}

async function downloadPdfBuffer(url: string): Promise<Buffer> {
  const buf = await fetchBuffer(url);
  if (buf.slice(0, 4).toString() !== "%PDF") throw new Error("Not a PDF");
  if (buf.length < 5000) throw new Error("PDF too small");
  return buf;
}

async function extractPdfText(
  buf: Buffer,
  label: string,
  brand?: string,
  model?: string,
): Promise<string> {
  const text = normalizeText(await extractTextFromBuffer(buf, "manual.pdf"));
  if (!isSubstantive(text)) throw new Error(`PDF text too short (${text.length} chars) for ${label}`);
  if (brand && model && !isRelevantManual(text, brand, model)) {
    throw new Error(`PDF not relevant to ${brand} ${model}`);
  }
  return capText(text);
}

async function extractHtmlText(url: string): Promise<string> {
  const buf = await fetchBuffer(url);
  if (url.toLowerCase().includes(".pdf") || buf.slice(0, 4).toString() === "%PDF") {
    return extractPdfText(buf, url);
  }

  const html = buf.toString("utf8");
  const $ = cheerio.load(html);
  $("script, style, nav, header, footer, noscript, iframe").remove();

  const main =
    $("main").text() ||
    $("article").text() ||
    $('[role="main"]').text() ||
    $(".manual-content, .content, #content, .support-content").text() ||
    $("body").text();

  const text = capText(normalizeText(main));
  if (!isSubstantive(text)) throw new Error(`HTML text too short (${text.length} chars)`);
  return text;
}

function findPdfLinksInHtml(html: string, baseUrl: string): string[] {
  const $ = cheerio.load(html);
  const links = new Set<string>();

  $("a[href]").each((_, el) => {
    const href = $(el).attr("href");
    if (!href) return;
    try {
      const absolute = new URL(href, baseUrl).href;
      if (absolute.toLowerCase().includes(".pdf")) links.add(absolute);
    } catch {
      // ignore bad URLs
    }
  });

  return [...links].slice(0, 10);
}

async function searchPdfUrls(query: string): Promise<string[]> {
  const url = `https://html.duckduckgo.com/html/?q=${encodeURIComponent(query)}`;
  const res = await fetch(url, { headers: { "User-Agent": USER_AGENT } });
  if (!res.ok) return [];
  const html = await res.text();
  const links = new Set<string>();

  const hrefRegex = /href="([^"]+)"/g;
  let match: RegExpExecArray | null;
  while ((match = hrefRegex.exec(html)) !== null) {
    const href = match[1];
    if (href.includes(".pdf")) links.add(href);
    if (href.includes("uddg=")) {
      try {
        const decoded = decodeURIComponent(href.split("uddg=")[1]?.split("&")[0] ?? "");
        if (decoded.includes(".pdf")) links.add(decoded);
      } catch {
        // ignore
      }
    }
  }

  return [...links].slice(0, 8);
}

function getLocalPdfPath(slug: string): string | null {
  const dir = path.join(MANUALS_ROOT, slug);
  if (!fs.existsSync(dir)) return null;
  const pdf = fs.readdirSync(dir).find((f) => f.toLowerCase().endsWith(".pdf"));
  return pdf ? path.join(dir, pdf) : null;
}

function getPriorityEntry(slug: string) {
  return PRIORITY_MANUALS.find((p) => p.id === slug);
}

async function tryLocalPdf(slug: string): Promise<{ text: string; tier: string } | null> {
  const pdfPath = getLocalPdfPath(slug);
  if (!pdfPath) return null;
  const buf = fs.readFileSync(pdfPath);
  const text = await extractPdfText(buf, pdfPath);
  return { text, tier: "tier1_local_pdf" };
}

async function tryDirectPdfUrl(manualUrl: string): Promise<{ text: string; tier: string } | null> {
  if (!manualUrl.toLowerCase().includes(".pdf")) return null;
  const buf = await downloadPdfBuffer(manualUrl);
  const text = await extractPdfText(buf, manualUrl);
  return { text, tier: "tier2_direct_pdf" };
}

async function tryPdfLinksOnPage(manualUrl: string): Promise<{ text: string; tier: string } | null> {
  const res = await fetch(manualUrl, { headers: { "User-Agent": USER_AGENT }, redirect: "follow" });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const html = await res.text();
  const links = findPdfLinksInHtml(html, manualUrl);

  for (const link of links) {
    try {
      const buf = await downloadPdfBuffer(link);
      const text = await extractPdfText(buf, link);
      return { text, tier: "tier3_page_pdf_link" };
    } catch {
      // try next
    }
  }
  return null;
}

async function tryPriorityPdfs(slug: string): Promise<{ text: string; tier: string } | null> {
  const entry = getPriorityEntry(slug);
  if (!entry) return null;

  for (const url of entry.urls) {
    try {
      if (url.toLowerCase().includes(".pdf")) {
        const buf = await downloadPdfBuffer(url);
        const text = await extractPdfText(buf, url);
        return { text, tier: "tier4_priority_pdf" };
      }
      const text = await extractHtmlText(url);
      return { text, tier: "tier4_priority_html" };
    } catch {
      // try next URL
    }
  }
  return null;
}

async function tryHtmlScrape(manualUrl: string): Promise<{ text: string; tier: string } | null> {
  const text = await extractHtmlText(manualUrl);
  return { text, tier: "tier5_html_scrape" };
}

async function tryDdgPdfSearch(
  brand: string,
  model: string,
): Promise<{ text: string; tier: string } | null> {
  const queries = [
    `${brand} ${model} user manual pdf`,
    `${brand} ${model} instruction manual pdf`,
  ];

  for (const query of queries) {
    const urls = await searchPdfUrls(query);
    for (const rawUrl of urls) {
      let url = rawUrl;
      if (url.startsWith("//")) url = `https:${url}`;
      if (!url.startsWith("http")) continue;
      try {
        const buf = await downloadPdfBuffer(url);
        const text = await extractPdfText(buf, url);
        return { text, tier: "tier6_ddg_pdf" };
      } catch {
        // try next
      }
    }
    await sleep(RATE_LIMIT_MS);
  }
  return null;
}

async function scrapeManual(
  row: CatalogRow,
): Promise<{ body: string; tier: string; textSource: string } | null> {
  if (!row.manual_url) return null;

  const slug = slugify(row.brand, row.model);
  const tiers: Array<() => Promise<{ text: string; tier: string } | null>> = [
    () => tryLocalPdf(slug),
    () => tryDirectPdfUrl(row.manual_url!),
    () => tryPdfLinksOnPage(row.manual_url!),
    () => tryPriorityPdfs(slug),
    () => tryHtmlScrape(row.manual_url!),
    () => tryDdgPdfSearch(row.brand, row.model),
  ];

  for (const attempt of tiers) {
    try {
      const result = await attempt();
      if (result) {
        const textSource = result.tier.includes("html") ? "manual_html+metadata" : "manual_pdf+metadata";
        return { body: result.text, tier: result.tier, textSource };
      }
    } catch {
      // continue to next tier
    }
    await sleep(RATE_LIMIT_MS);
  }

  return null;
}

function buildChunksFromFallback(
  row: CatalogRow,
  existing: KnowledgeChunk[] | undefined,
): { chunks: string[]; textSource: string } {
  if (existing?.length) {
    return {
      chunks: existing.map((c) => c.text),
      textSource: existing[0].text_source,
    };
  }

  const preamble = buildMetadataPreamble(row, null);
  return { chunks: [preamble], textSource: "metadata_only" };
}

function buildChunksFromScrape(
  row: CatalogRow,
  accessories: string | null,
  manualBody: string,
  textSource: string,
): string[] {
  const preamble = buildMetadataPreamble(row, accessories);
  const combined = `${preamble}\n\n${manualBody}`;
  return chunkText(combined, CHUNK_MAX, CHUNK_OVERLAP).chunks;
}

function toKnowledgeChunks(
  row: CatalogRow,
  textChunks: string[],
  textSource: string,
): KnowledgeChunk[] {
  const total = textChunks.length;
  return textChunks.map((text, index) => ({
    id: `${row.product_id}_chunk${index}`,
    product_id: row.product_id,
    product_name: row.product_name,
    brand: row.brand,
    model: row.model,
    category: row.category,
    asset_tag_ids: row.asset_tag_ids,
    unit_count: row.unit_count,
    statuses: row.statuses,
    manual_url: row.manual_url,
    text_source: textSource,
    chunk_index: index,
    chunk_total: total,
    text,
  }));
}

function parseArgs(): CliArgs {
  const argv = process.argv.slice(2);
  const get = (flag: string): string | null => {
    const idx = argv.indexOf(flag);
    return idx >= 0 ? argv[idx + 1] ?? null : null;
  };

  return {
    catalog:
      get("--catalog") ??
      path.join(PROJECT_ROOT, "backend", "data", "equipment_catalog_index.csv"),
    existing:
      get("--existing") ??
      path.join(PROJECT_ROOT, "backend", "data", "equipment_knowledge_base.jsonl"),
    out:
      get("--out") ??
      path.join(PROJECT_ROOT, "backend", "data", "equipment_knowledge_base.jsonl"),
    report: get("--report") ?? path.join(PROJECT_ROOT, "backend", "data", "scrape_report.json"),
    limit: Number(get("--limit") ?? "Infinity"),
    productId: get("--product-id"),
    dryRun: argv.includes("--dry-run"),
    force: argv.includes("--force"),
  };
}

async function processProduct(
  row: CatalogRow,
  existingByProduct: Map<string, KnowledgeChunk[]>,
): Promise<{ chunks: KnowledgeChunk[]; report: ScrapeReportEntry }> {
  const existing = existingByProduct.get(row.product_id);
  const accessories = extractAccessories(existing);

  let textChunks: string[];
  let textSource: string;
  let status: ScrapeReportEntry["status"] = "skipped";
  let tier: string | undefined;
  let error: string | undefined;

  if (row.manual_url) {
    try {
      const scraped = await scrapeManual(row);
      if (scraped) {
        textChunks = buildChunksFromScrape(row, accessories, scraped.body, scraped.textSource);
        textSource = scraped.textSource;
        status = "ok";
        tier = scraped.tier;
      } else {
        const fallback = buildChunksFromFallback(row, existing);
        textChunks = fallback.chunks;
        textSource = fallback.textSource;
        status = "fallback";
        error = "All scrape tiers failed";
      }
    } catch (err) {
      const fallback = buildChunksFromFallback(row, existing);
      textChunks = fallback.chunks;
      textSource = fallback.textSource;
      status = "fallback";
      error = (err as Error).message;
    }
  } else {
    const fallback = buildChunksFromFallback(row, existing);
    textChunks = fallback.chunks;
    textSource = fallback.textSource;
    status = "skipped";
  }

  const chunks = toKnowledgeChunks(row, textChunks, textSource);
  const charCount = textChunks.join("").length;

  return {
    chunks,
    report: {
      product_id: row.product_id,
      product_name: row.product_name,
      status,
      tier,
      text_source: textSource,
      char_count: charCount,
      chunk_count: chunks.length,
      error,
    },
  };
}

async function main(): Promise<void> {
  const args = parseArgs();

  if (!fs.existsSync(args.catalog)) {
    console.error("Catalog not found:", args.catalog);
    process.exit(1);
  }

  const catalog = loadCatalog(args.catalog);
  let rows = catalog;

  if (args.productId) {
    rows = rows.filter((r) => r.product_id === args.productId);
    if (!rows.length) {
      console.error("Product not found:", args.productId);
      process.exit(1);
    }
  }

  if (Number.isFinite(args.limit)) {
    rows = rows.slice(0, args.limit);
  }

  const existingByProduct = loadExistingJsonl(args.existing);
  const allChunks: KnowledgeChunk[] = [];
  const reports: ScrapeReportEntry[] = [];

  console.log(`Processing ${rows.length} products from catalog...`);

  for (const [index, row] of rows.entries()) {
    process.stdout.write(`[${index + 1}/${rows.length}] ${row.product_name.slice(0, 50)} ... `);
    const { chunks, report } = await processProduct(row, existingByProduct);
    allChunks.push(...chunks);
    reports.push(report);
    console.log(`${report.status} (${report.text_source}, ${report.chunk_count} chunks)`);
  }

  // Limited run: preserve unprocessed products from existing JSONL
  const isLimitedRun = Number.isFinite(args.limit) && args.limit < catalog.length;
  if (isLimitedRun && !args.productId) {
    const processedIds = new Set(rows.map((r) => r.product_id));
    for (const row of catalog) {
      if (processedIds.has(row.product_id)) continue;
      const existing = existingByProduct.get(row.product_id);
      if (existing?.length) allChunks.push(...existing);
    }
  } else if (args.productId) {
    for (const [pid, chunks] of existingByProduct) {
      if (pid !== args.productId) allChunks.push(...chunks);
    }
  }

  const reportPayload = {
    generatedAt: new Date().toISOString(),
    catalog: args.catalog,
    productsProcessed: rows.length,
    summary: {
      ok: reports.filter((r) => r.status === "ok").length,
      fallback: reports.filter((r) => r.status === "fallback").length,
      skipped: reports.filter((r) => r.status === "skipped").length,
    },
    entries: reports,
  };

  if (args.dryRun) {
    console.log("\nDry run — no files written.");
    console.log(JSON.stringify(reportPayload.summary, null, 2));
    return;
  }

  fs.mkdirSync(path.dirname(args.out), { recursive: true });
  fs.mkdirSync(path.dirname(args.report), { recursive: true });

  const jsonl = allChunks.map((c) => JSON.stringify(c)).join("\n") + "\n";
  fs.writeFileSync(args.out, jsonl);
  fs.writeFileSync(args.report, JSON.stringify(reportPayload, null, 2));

  console.log(`\nWrote ${allChunks.length} chunks → ${args.out}`);
  console.log(`Report → ${args.report}`);
  console.log("Summary:", reportPayload.summary);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
