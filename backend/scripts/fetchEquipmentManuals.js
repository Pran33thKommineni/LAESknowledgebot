/**
 * Fetch manufacturer manuals for unique LAES inventory products.
 * Saves PDFs under: LAES FOLDER/Equipment Manuals/{product-slug}/
 * Writes manifest.json with status per product.
 *
 * Usage:
 *   node scripts/fetchEquipmentManuals.js [--limit N] [--force]
 */
const fs = require("fs");
const path = require("path");
const XLSX = require("xlsx");

const PROJECT_ROOT = path.resolve(__dirname, "..", "..");
const LAES_FOLDER = path.join(PROJECT_ROOT, "LAES FOLDER");
const INVENTORY_FILE = path.join(LAES_FOLDER, "Copy of LAES Equipment.xlsx");
const MANUALS_ROOT = path.join(LAES_FOLDER, "Equipment Manuals");
const MANIFEST_PATH = path.join(MANUALS_ROOT, "manifest.json");

const SKIP_KEYWORDS = [
  "cable",
  "usb-c",
  "battery",
  "charger",
  "power bank",
  "link cable",
  "dry erase marker",
  "mini eraser",
  "things that make us smart",
  "book",
  "filter",
  "strap",
  "windscreen",
  "clip magnet",
  "extension strap",
  "ankle band",
  "wristband",
  "hip clip",
  "head band",
  "carrying pouch",
  "case",
  "cover",
  "pouch",
  "bag only",
];

function slugify(...parts) {
  return parts
    .join(" ")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/(^-|-$)/g, "");
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function loadProducts() {
  const wb = XLSX.readFile(INVENTORY_FILE);
  const rows = XLSX.utils.sheet_to_json(wb.Sheets[wb.SheetNames[0]], { defval: "" });
  const map = new Map();

  for (const row of rows) {
    const brand = String(row.Brand ?? "").trim();
    const model = String(row.Model ?? "").trim();
    const description = String(row.Description ?? "").trim();
    if (!brand && !model) continue;

    const id = slugify(brand, model);
    if (!map.has(id)) {
      map.set(id, { id, brand, model, descriptions: new Set() });
    }
    if (description) map.get(id).descriptions.add(description);
  }

  return [...map.values()].map((p) => ({
    ...p,
    descriptions: [...p.descriptions],
  }));
}

function shouldSkip(product) {
  const haystack = `${product.brand} ${product.model} ${product.descriptions.join(" ")}`.toLowerCase();
  if (!product.model || product.model === "?" || product.model === "N/A") {
    if (SKIP_KEYWORDS.some((kw) => haystack.includes(kw))) return true;
  }
  return SKIP_KEYWORDS.some((kw) => haystack.includes(kw) && haystack.length < 80);
}

function loadManifest() {
  if (!fs.existsSync(MANIFEST_PATH)) return {};
  try {
    return JSON.parse(fs.readFileSync(MANIFEST_PATH, "utf8"));
  } catch {
    return {};
  }
}

function saveManifest(manifest) {
  fs.mkdirSync(MANUALS_ROOT, { recursive: true });
  fs.writeFileSync(MANIFEST_PATH, JSON.stringify(manifest, null, 2));
}

async function searchPdfUrls(query) {
  const url = `https://html.duckduckgo.com/html/?q=${encodeURIComponent(query)}`;
  const res = await fetch(url, {
    headers: {
      "User-Agent":
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    },
  });
  if (!res.ok) return [];
  const html = await res.text();
  const links = new Set();

  const hrefRegex = /href="([^"]+)"/g;
  let match;
  while ((match = hrefRegex.exec(html)) !== null) {
    const href = match[1];
    if (href.includes(".pdf")) links.add(href);
    if (href.includes("uddg=")) {
      try {
        const decoded = decodeURIComponent(href.split("uddg=")[1]?.split("&")[0] ?? "");
        if (decoded.includes(".pdf")) links.add(decoded);
      } catch {
        // ignore decode errors
      }
    }
  }

  return [...links].slice(0, 8);
}

async function downloadPdf(url, destPath) {
  const res = await fetch(url, {
    headers: {
      "User-Agent":
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    },
    redirect: "follow",
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const contentType = res.headers.get("content-type") || "";
  const buf = Buffer.from(await res.arrayBuffer());
  if (!contentType.includes("pdf") && !url.toLowerCase().includes(".pdf")) {
    if (buf.slice(0, 4).toString() !== "%PDF") {
      throw new Error("Not a PDF");
    }
  }
  if (buf.length < 5000) throw new Error("PDF too small");
  fs.writeFileSync(destPath, buf);
  return buf.length;
}

async function fetchManualForProduct(product) {
  const productDir = path.join(MANUALS_ROOT, product.id);
  fs.mkdirSync(productDir, { recursive: true });

  const existingPdf = fs.readdirSync(productDir).find((f) => f.toLowerCase().endsWith(".pdf"));
  if (existingPdf) {
    return { status: "found", file: existingPdf, sourceUrl: "existing" };
  }

  if (shouldSkip(product)) {
    fs.writeFileSync(
      path.join(productDir, "README.txt"),
      `Manual fetch skipped for accessory/low-value item.\nBrand: ${product.brand}\nModel: ${product.model}\n`,
    );
    return { status: "skipped" };
  }

  const queries = [
    `${product.brand} ${product.model} user manual pdf`,
    `${product.brand} ${product.model} instruction manual pdf`,
    `${product.brand} ${product.model} manual filetype:pdf`,
  ];

  for (const query of queries) {
    const urls = await searchPdfUrls(query);
    for (const rawUrl of urls) {
      let url = rawUrl;
      if (url.startsWith("//")) url = `https:${url}`;
      if (!url.startsWith("http")) continue;
      try {
        const dest = path.join(productDir, "manual.pdf");
        const size = await downloadPdf(url, dest);
        return { status: "found", file: "manual.pdf", sourceUrl: url, size };
      } catch {
        // try next url
      }
    }
    await sleep(1200);
  }

  fs.writeFileSync(
    path.join(productDir, "README.txt"),
    `No manual PDF found automatically.\nBrand: ${product.brand}\nModel: ${product.model}\nSearch: https://www.google.com/search?q=${encodeURIComponent(`${product.brand} ${product.model} manual pdf`)}\n`,
  );
  return { status: "missing" };
}

async function main() {
  const args = process.argv.slice(2);
  const limitIdx = args.indexOf("--limit");
  const limit = limitIdx >= 0 ? Number(args[limitIdx + 1]) : Infinity;
  const force = args.includes("--force");

  if (!fs.existsSync(INVENTORY_FILE)) {
    console.error("Inventory file not found:", INVENTORY_FILE);
    process.exit(1);
  }

  fs.mkdirSync(MANUALS_ROOT, { recursive: true });
  const products = loadProducts();
  const manifest = loadManifest();

  console.log(`Products to process: ${Math.min(products.length, limit)} / ${products.length}`);

  let found = 0;
  let missing = 0;
  let skipped = 0;

  for (const [index, product] of products.slice(0, limit).entries()) {
    if (!force && manifest[product.id]?.status === "found") {
      found += 1;
      continue;
    }
    if (!force && manifest[product.id]?.status === "skipped") {
      skipped += 1;
      continue;
    }

    process.stdout.write(`[${index + 1}/${Math.min(products.length, limit)}] ${product.brand} ${product.model} ... `);
    try {
      const result = await fetchManualForProduct(product);
      manifest[product.id] = {
        brand: product.brand,
        model: product.model,
        ...result,
        fetchedAt: new Date().toISOString(),
      };
      saveManifest(manifest);
      if (result.status === "found") found += 1;
      else if (result.status === "skipped") skipped += 1;
      else missing += 1;
      console.log(result.status);
    } catch (err) {
      manifest[product.id] = {
        brand: product.brand,
        model: product.model,
        status: "error",
        error: err.message,
        fetchedAt: new Date().toISOString(),
      };
      saveManifest(manifest);
      missing += 1;
      console.log("error:", err.message);
    }

    await sleep(1500);
  }

  console.log(`\nDone. Found: ${found}, Missing: ${missing}, Skipped: ${skipped}`);
  console.log(`Manifest: ${MANIFEST_PATH}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
