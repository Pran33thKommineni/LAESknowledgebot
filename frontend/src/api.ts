export const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

export interface EquipmentSummary {
  id: string;
  name: string;
  description: string;
  productCount: number;
  assetCount: number;
  manualCount: number;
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

export interface EquipmentDetail extends EquipmentSummary {
  products: CatalogProductSummary[];
  sampleQuestions: string[];
}

export interface CatalogProductDetail extends CatalogProductSummary {
  sections: { index: number; total: number; text: string }[];
  sampleQuestions: string[];
}

export interface EquipmentStats {
  productCount: number;
  assetCount: number;
  manualCount: number;
  categoryCount: number;
  sourceFile: string;
}

export async function fetchEquipmentList(): Promise<EquipmentSummary[]> {
  const res = await fetch(`${API_BASE}/api/equipment`);
  if (!res.ok) throw new Error("Failed to load equipment");
  const body = (await res.json()) as { equipment: EquipmentSummary[] };
  return body.equipment;
}

export async function fetchEquipmentStats(): Promise<EquipmentStats> {
  const res = await fetch(`${API_BASE}/api/equipment/stats`);
  if (!res.ok) throw new Error("Failed to load equipment stats");
  return (await res.json()) as EquipmentStats;
}

export async function fetchEquipmentDetail(id: string): Promise<EquipmentDetail> {
  const res = await fetch(`${API_BASE}/api/equipment/${encodeURIComponent(id)}`);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error((body as { error?: string }).error || "Failed to load equipment");
  }
  return (await res.json()) as EquipmentDetail;
}

export interface UsageTotals {
  apiCalls: number;
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  successCount: number;
  failureCount: number;
}

export interface UsageProviderSummary extends UsageTotals {
  provider: "cohere" | "groq";
  operations: Record<string, UsageTotals>;
}

export interface UsageEventRow {
  id: number;
  provider: "cohere" | "groq";
  operation: string;
  apiCalls: number;
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  success: boolean;
  errorMessage: string | null;
  createdAt: string;
}

export interface UsageSummary {
  generatedAt: string;
  sessionStartedAt: string;
  providers: {
    cohere: UsageProviderSummary;
    groq: UsageProviderSummary;
  };
  recentEvents: UsageEventRow[];
  limits: {
    cohere: { trialApiCallsPerMonth: number; note: string };
    groq: { model: string; tokensPerMinute: number; note: string };
  };
  index: {
    totalChunks: number;
    embeddedChunks: number;
    missingEmbeddings: number;
  };
  lastMinute: {
    cohereInputTokens: number;
    groqTotalTokens: number;
  };
}

export async function fetchUsageSummary(): Promise<UsageSummary> {
  const res = await fetch(`${API_BASE}/api/usage`);
  if (!res.ok) throw new Error("Failed to load usage summary");
  return (await res.json()) as UsageSummary;
}

export async function fetchCatalogProduct(productId: string): Promise<CatalogProductDetail> {
  const res = await fetch(`${API_BASE}/api/equipment/product/${encodeURIComponent(productId)}`);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error((body as { error?: string }).error || "Failed to load product");
  }
  return (await res.json()) as CatalogProductDetail;
}
