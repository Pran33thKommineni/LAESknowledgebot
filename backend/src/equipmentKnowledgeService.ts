import fs from "fs";
import path from "path";
import { config } from "./config";

export interface KnowledgeChunk {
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

export interface CatalogProductSummary {
  productId: string;
  productName: string;
  brand: string;
  model: string;
  category: string;
  categorySlug: string;
  unitCount: number;
  assetTagIds: string[];
  statuses: string[];
  manualUrl: string | null;
  textSource: string;
  hasManual: boolean;
  chunkCount: number;
  preview: string;
}

export interface CatalogProductDetail extends CatalogProductSummary {
  sections: { index: number; total: number; text: string }[];
  sampleQuestions: string[];
}

export interface CatalogCategorySummary {
  id: string;
  name: string;
  productCount: number;
  assetCount: number;
  manualCount: number;
  description: string;
}

export interface CatalogCategoryDetail extends CatalogCategorySummary {
  products: CatalogProductSummary[];
  sampleQuestions: string[];
}

const CATEGORY_QUESTIONS: Record<string, string[]> = {
  "vr/ar": [
    "How do I set up a Meta Quest 3 for a VR session?",
    "How do I connect Quest Link to a PC?",
  ],
  camera: [
    "How do I set up the Canon EOS R6?",
    "What accessories come with the studio cameras?",
  ],
  audio: [
    "How do I connect a wireless lavalier microphone?",
    "How do I set up the Focusrite audio interface?",
  ],
  "motion capture": [
    "How do I calibrate the Sony Mocopi kit?",
    "What is the clearance area for mocap sessions?",
  ],
  projector: [
    "How do I set up the Anker Nebula Capsule projector?",
    "How do I prepare media for projection?",
  ],
};

const DEFAULT_QUESTIONS = [
  "How do I check out equipment in Asset Tiger?",
  "What equipment is available in ETS?",
];

let cache: {
  mtimeMs: number;
  products: Map<string, CatalogProductDetail>;
  categories: CatalogCategorySummary[];
} | null = null;

function knowledgeBasePath(): string {
  const env = (process.env.EQUIPMENT_KB_PATH || "").trim();
  if (env && fs.existsSync(env)) return path.resolve(env);
  const candidates = [
    path.join(__dirname, "..", "data", "equipment_knowledge_base.jsonl"),
    path.join(config.localLaesFolder, "..", "backend", "data", "equipment_knowledge_base.jsonl"),
  ];
  for (const p of candidates) {
    if (fs.existsSync(p)) return p;
  }
  return candidates[0];
}

function categorySlug(category: string): string {
  return category
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/(^-|-$)/g, "");
}

function categoryLabel(slug: string, fallback?: string): string {
  if (fallback) return fallback;
  return slug
    .split("-")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

function hasScrapedManual(textSource: string): boolean {
  return textSource.startsWith("manual_pdf") || textSource.startsWith("manual_html");
}

function extractPreview(chunks: KnowledgeChunk[]): string {
  const full = chunks.map((c) => c.text).join(" ");
  const body = full.includes("\n\n") ? full.split("\n\n").slice(1).join("\n\n") : full;
  const cleaned = body.replace(/\s+/g, " ").trim();
  if (cleaned.length <= 320) return cleaned;
  return `${cleaned.slice(0, 320)}…`;
}

function buildSampleQuestions(productName: string, category: string): string[] {
  const catQs = CATEGORY_QUESTIONS[category.toLowerCase()] ?? DEFAULT_QUESTIONS;
  return [`How do I set up the ${productName}?`, ...catQs.slice(0, 2)];
}

function loadCache(): typeof cache {
  const filePath = knowledgeBasePath();
  if (!fs.existsSync(filePath)) {
    throw new Error(`Equipment knowledge base not found: ${filePath}`);
  }

  const stat = fs.statSync(filePath);
  if (cache && cache.mtimeMs === stat.mtimeMs) return cache;

  const lines = fs.readFileSync(filePath, "utf8").trim().split("\n").filter(Boolean);
  const byProduct = new Map<string, KnowledgeChunk[]>();

  for (const line of lines) {
    const chunk = JSON.parse(line) as KnowledgeChunk;
    if (!byProduct.has(chunk.product_id)) byProduct.set(chunk.product_id, []);
    byProduct.get(chunk.product_id)!.push(chunk);
  }

  const products = new Map<string, CatalogProductDetail>();
  const categoryAgg = new Map<
    string,
    { name: string; productCount: number; assetCount: number; manualCount: number }
  >();

  for (const [productId, chunks] of byProduct) {
    chunks.sort((a, b) => a.chunk_index - b.chunk_index);
    const first = chunks[0];
    const slug = categorySlug(first.category);

    if (!categoryAgg.has(slug)) {
      categoryAgg.set(slug, {
        name: first.category,
        productCount: 0,
        assetCount: 0,
        manualCount: 0,
      });
    }
    const cat = categoryAgg.get(slug)!;
    cat.productCount += 1;
    cat.assetCount += first.unit_count;
    if (hasScrapedManual(first.text_source)) cat.manualCount += 1;

    const detail: CatalogProductDetail = {
      productId,
      productName: first.product_name,
      brand: first.brand,
      model: first.model,
      category: first.category,
      categorySlug: slug,
      unitCount: first.unit_count,
      assetTagIds: first.asset_tag_ids,
      statuses: first.statuses,
      manualUrl: first.manual_url,
      textSource: first.text_source,
      hasManual: hasScrapedManual(first.text_source),
      chunkCount: chunks.length,
      preview: extractPreview(chunks),
      sections: chunks.map((c) => ({
        index: c.chunk_index,
        total: c.chunk_total,
        text: c.text,
      })),
      sampleQuestions: buildSampleQuestions(first.product_name, first.category),
    };
    products.set(productId, detail);
  }

  const categories: CatalogCategorySummary[] = [...categoryAgg.entries()]
    .map(([id, c]) => ({
      id,
      name: categoryLabel(id, c.name),
      productCount: c.productCount,
      assetCount: c.assetCount,
      manualCount: c.manualCount,
      description: `${c.productCount} product line(s), ${c.assetCount} asset(s), ${c.manualCount} with scraped manuals.`,
    }))
    .sort((a, b) => a.name.localeCompare(b.name));

  cache = { mtimeMs: stat.mtimeMs, products, categories };
  return cache;
}

export function getKnowledgeBasePath(): string {
  return knowledgeBasePath();
}

export function listCatalogCategories(): CatalogCategorySummary[] {
  return loadCache()!.categories;
}

export function getCatalogCategory(categoryId: string): CatalogCategoryDetail | null {
  const data = loadCache()!;
  const category = data.categories.find((c) => c.id === categoryId);
  if (!category) return null;

  const products = [...data.products.values()]
    .filter((p) => p.categorySlug === categoryId)
    .sort((a, b) => a.productName.localeCompare(b.productName))
    .map(
      (p): CatalogProductSummary => ({
        productId: p.productId,
        productName: p.productName,
        brand: p.brand,
        model: p.model,
        category: p.category,
        categorySlug: p.categorySlug,
        unitCount: p.unitCount,
        assetTagIds: p.assetTagIds,
        statuses: p.statuses,
        manualUrl: p.manualUrl,
        textSource: p.textSource,
        hasManual: p.hasManual,
        chunkCount: p.chunkCount,
        preview: p.preview,
      }),
    );

  return {
    ...category,
    products,
    sampleQuestions: CATEGORY_QUESTIONS[category.name.toLowerCase()] ?? DEFAULT_QUESTIONS,
  };
}

export function getCatalogProduct(productId: string): CatalogProductDetail | null {
  return loadCache()!.products.get(productId) ?? null;
}

export function getCatalogStats(): {
  productCount: number;
  assetCount: number;
  manualCount: number;
  categoryCount: number;
  sourceFile: string;
} {
  const data = loadCache()!;
  const products = [...data.products.values()];
  return {
    productCount: products.length,
    assetCount: products.reduce((s, p) => s + p.unitCount, 0),
    manualCount: products.filter((p) => p.hasManual).length,
    categoryCount: data.categories.length,
    sourceFile: path.basename(knowledgeBasePath()),
  };
}
