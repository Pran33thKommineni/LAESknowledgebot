import fs from "fs";
import path from "path";
import * as XLSX from "xlsx";
import { config } from "./config";

export interface InventoryAsset {
  assetTagId: string;
  description: string;
  brand: string;
  model: string;
  accessories: string;
  status: string;
}

export interface InventoryProduct {
  id: string;
  brand: string;
  model: string;
  descriptions: string[];
  assetCount: number;
  assets: InventoryAsset[];
  categoryId: string;
  categoryName: string;
  manualPath?: string;
  manualStatus?: "found" | "missing" | "skipped";
}

interface CategoryRule {
  id: string;
  name: string;
  keywords: string[];
}

const CATEGORY_RULES: CategoryRule[] = [
  { id: "360-cameras", name: "360 Cameras & VR", keywords: ["360", "quest", "vr", "insta360", "spherical", "haptic vest", "woojer"] },
  { id: "barco-projector", name: "BARCO Projector", keywords: ["barco"] },
  { id: "motion-capture", name: "Motion Capture", keywords: ["mocopi", "motion capture", "mocap", "optitrack"] },
  { id: "sound-system", name: "Sound System", keywords: ["speaker", "subwoofer", "microphone", "mic ", "mixer", "amplifier", "shure", "akg", "s6", "woofer", "lavalier", "audio interface"] },
  { id: "theatrical-lighting-system", name: "Theatrical Lighting", keywords: ["light", "dmx", "par light", "led wall", "chimera", "reflector"] },
  { id: "tripods-and-monopods", name: "Tripods & Support", keywords: ["tripod", "monopod", "gimbal", "slider", "backdrop stand"] },
  { id: "tablets", name: "Tablets & Computers", keywords: ["ipad", "tablet", "alienware", "macbook", "laptop"] },
  { id: "cameras", name: "Cameras & Lenses", keywords: ["canon", "camera", "lens", "osmo", "gopro", "blackmagic", "converter sdi"] },
  { id: "projectors", name: "Projectors & Displays", keywords: ["projector", "nebula", "apple tv", "blu-ray", "dvd", "monitor"] },
  { id: "genie-scissor-lift", name: "Genie Scissor Lift", keywords: ["genie", "scissor", "lift", "mewp"] },
  { id: "production", name: "Production Tools", keywords: ["clapper", "slate", "wagon", "reflector", "foam cutter"] },
  { id: "storage-power", name: "Storage & Power", keywords: ["ssd", "power bank", "charger", "battery", "cable", "usb"] },
  { id: "general", name: "General Equipment", keywords: [] },
];

const INVENTORY_FILENAME = "Copy of LAES Equipment.xlsx";
const MANUALS_FOLDER = "Equipment Manuals";

function slugify(...parts: string[]): string {
  return parts
    .join(" ")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/(^-|-$)/g, "");
}

function inventoryPath(): string {
  return path.join(config.localLaesFolder, INVENTORY_FILENAME);
}

function manualsRoot(): string {
  return path.join(config.localLaesFolder, MANUALS_FOLDER);
}

function assignCategory(brand: string, model: string, descriptions: string[]): CategoryRule {
  const haystack = `${brand} ${model} ${descriptions.join(" ")}`.toLowerCase();
  for (const rule of CATEGORY_RULES) {
    if (rule.id === "general") continue;
    if (rule.keywords.some((kw) => haystack.includes(kw))) return rule;
  }
  return CATEGORY_RULES.find((r) => r.id === "general")!;
}

function loadManifest(): Record<string, { status: string; sourceUrl?: string; file?: string }> {
  const manifestPath = path.join(manualsRoot(), "manifest.json");
  if (!fs.existsSync(manifestPath)) return {};
  try {
    return JSON.parse(fs.readFileSync(manifestPath, "utf8")) as Record<
      string,
      { status: string; sourceUrl?: string; file?: string }
    >;
  } catch {
    return {};
  }
}

function findManualFile(productId: string): string | undefined {
  const dir = path.join(manualsRoot(), productId);
  if (!fs.existsSync(dir)) return undefined;
  const files = fs.readdirSync(dir);
  const pdf = files.find((f) => f.toLowerCase().endsWith(".pdf"));
  return pdf ? path.join(MANUALS_FOLDER, productId, pdf) : undefined;
}

export function loadInventoryProducts(): InventoryProduct[] {
  const filePath = inventoryPath();
  if (!fs.existsSync(filePath)) {
    throw new Error(`Equipment inventory not found: ${filePath}`);
  }

  const wb = XLSX.readFile(filePath);
  const sheet = wb.Sheets[wb.SheetNames[0]];
  const rows = XLSX.utils.sheet_to_json<Record<string, string>>(sheet, { defval: "" });
  const manifest = loadManifest();

  const byKey = new Map<string, InventoryProduct>();

  for (const row of rows) {
    const brand = String(row.Brand ?? "").trim();
    const model = String(row.Model ?? "").trim();
    const description = String(row.Description ?? "").trim();
    if (!brand && !model && !description) continue;

    const key = slugify(brand, model);
    const category = assignCategory(brand, model, [description]);

    if (!byKey.has(key)) {
      byKey.set(key, {
        id: key,
        brand,
        model,
        descriptions: [],
        assetCount: 0,
        assets: [],
        categoryId: category.id,
        categoryName: category.name,
      });
    }

    const product = byKey.get(key)!;
    product.assetCount += 1;
    if (description && !product.descriptions.includes(description)) {
      product.descriptions.push(description);
    }
    product.assets.push({
      assetTagId: String(row["Asset Tag ID"] ?? "").trim(),
      description,
      brand,
      model,
      accessories: String(row.Accessories ?? "").trim(),
      status: String(row.Status ?? "").trim(),
    });
  }

  return [...byKey.values()]
    .map((product) => {
      const manualPath = findManualFile(product.id);
      const manifestEntry = manifest[product.id];
      let manualStatus: InventoryProduct["manualStatus"] = "missing";
      if (manualPath) manualStatus = "found";
      else if (manifestEntry?.status === "skipped") manualStatus = "skipped";

      return {
        ...product,
        manualPath,
        manualStatus,
      };
    })
    .sort((a, b) => `${a.brand} ${a.model}`.localeCompare(`${b.brand} ${b.model}`));
}

export function getInventoryStats(): {
  totalAssets: number;
  uniqueProducts: number;
  manualsFound: number;
  inventoryFile: string;
} {
  const products = loadInventoryProducts();
  return {
    totalAssets: products.reduce((sum, p) => sum + p.assetCount, 0),
    uniqueProducts: products.length,
    manualsFound: products.filter((p) => p.manualPath).length,
    inventoryFile: INVENTORY_FILENAME,
  };
}

export function getProductById(id: string): InventoryProduct | null {
  return loadInventoryProducts().find((p) => p.id === id) ?? null;
}

export function listInventoryCategories(): {
  id: string;
  name: string;
  productCount: number;
  assetCount: number;
  manualCount: number;
}[] {
  const products = loadInventoryProducts();
  const categories = new Map<
    string,
    { id: string; name: string; productCount: number; assetCount: number; manualCount: number }
  >();

  for (const product of products) {
    if (!categories.has(product.categoryId)) {
      categories.set(product.categoryId, {
        id: product.categoryId,
        name: product.categoryName,
        productCount: 0,
        assetCount: 0,
        manualCount: 0,
      });
    }
    const cat = categories.get(product.categoryId)!;
    cat.productCount += 1;
    cat.assetCount += product.assetCount;
    if (product.manualPath) cat.manualCount += 1;
  }

  return [...categories.values()].sort((a, b) => a.name.localeCompare(b.name));
}

export function getProductsByCategory(categoryId: string): InventoryProduct[] {
  return loadInventoryProducts().filter((p) => p.categoryId === categoryId);
}

export { MANUALS_FOLDER, slugify as productSlug };
