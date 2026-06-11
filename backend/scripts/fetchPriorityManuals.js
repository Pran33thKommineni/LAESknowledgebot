/**
 * Download official manuals for priority LAES inventory items.
 * Usage: node scripts/fetchPriorityManuals.js [--force]
 */
const fs = require("fs");
const path = require("path");

const PROJECT_ROOT = path.resolve(__dirname, "..", "..");
const MANUALS_ROOT = path.join(PROJECT_ROOT, "LAES FOLDER", "Equipment Manuals");
const MANIFEST_PATH = path.join(MANUALS_ROOT, "manifest.json");

/** product slug (from inventory) -> curated official sources */
const PRIORITY_MANUALS = [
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
    supportPage: "https://www.sony.com/electronics/support/other-products-motion-capture-systems/qm-ss1/manuals",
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
    urls: [
      "https://onlinemanual.insta360.com/oner/1inch/en-us/faq/qa/operating-manual",
    ],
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
    id: "rokoko-smartsuit-pro-ii",
    label: "Rokoko Smartsuit Pro II",
    urls: [],
    supportPage: "https://support.rokoko.com/hc/en-us/categories/360002054818-Smartsuit-Pro-II",
  },
  {
    id: "rokoko-smartsuit-pro-i",
    label: "Rokoko Smartsuit Pro I",
    urls: [],
    supportPage: "https://support.rokoko.com/hc/en-us/categories/360000502258-Smartsuit-Pro",
  },
  {
    id: "gopro-max",
    label: "GoPro MAX",
    urls: ["https://gopro.com/en/us/support/hero-max-product-manual"],
    supportPage: "https://gopro.com/en/us/support/hero-max-product-manual",
  },
  {
    id: "focusrite-saffire-pro-40",
    label: "Focusrite Saffire PRO 40",
    urls: ["https://fael-downloads-prod.focusrite.com/customer/prod/downloads/saffire_pro_40_user_guide.pdf"],
    supportPage: "https://focusrite.com/downloads",
  },
  {
    id: "motu-828mk3",
    label: "MOTU 828mk3",
    urls: ["https://motu.com/download/828mk3_manual.pdf"],
    supportPage: "https://motu.com/products/audio/828mk3",
  },
  {
    id: "anker-nebula-capsule-3",
    label: "Anker Nebula Capsule 3",
    urls: [],
    supportPage: "https://www.seenebula.com/pages/download",
  },
  {
    id: "panasonic-dp-ub820",
    label: "Panasonic DP-UB820",
    urls: [],
    supportPage: "https://help.na.panasonic.com/answers/blu-ray-disc-player-dp-ub820k-operating-instructions",
  },
  {
    id: "vanguard-alta-pro-2",
    label: "Vanguard Alta Pro 2+",
    urls: [],
    supportPage: "https://vanguardworld.com/",
  },
  {
    id: "woofer-wjrv4bhnv-101-woojer4-made-for-meta-hifi",
    label: "Woojer Vest",
    urls: [],
    supportPage: "https://www.woojer.com/pages/support",
  },
];

function slugify(...parts) {
  return parts
    .join(" ")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/(^-|-$)/g, "");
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

async function downloadPdf(url, destPath) {
  const res = await fetch(url, {
    headers: {
      "User-Agent":
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    },
    redirect: "follow",
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  const buf = Buffer.from(await res.arrayBuffer());
  if (buf.slice(0, 4).toString() !== "%PDF") throw new Error("Not a PDF");
  if (buf.length < 5000) throw new Error("PDF too small");
  fs.writeFileSync(destPath, buf);
  return buf.length;
}

async function fetchItem(item, force) {
  const dir = path.join(MANUALS_ROOT, item.id);
  fs.mkdirSync(dir, { recursive: true });

  const existing = fs.readdirSync(dir).find((f) => f.toLowerCase().endsWith(".pdf"));
  if (existing && !force) {
    return { status: "found", file: existing, sourceUrl: "existing" };
  }

  for (const url of item.urls) {
    try {
      const dest = path.join(dir, "manual.pdf");
      const size = await downloadPdf(url, dest);
      return { status: "found", file: "manual.pdf", sourceUrl: url, size };
    } catch {
      // try next URL
    }
  }

  fs.writeFileSync(
    path.join(dir, "support-link.txt"),
    `${item.label}\nOfficial support: ${item.supportPage}\n`,
  );
  return { status: "missing", supportPage: item.supportPage };
}

async function main() {
  const force = process.argv.includes("--force");
  fs.mkdirSync(MANUALS_ROOT, { recursive: true });
  const manifest = loadManifest();

  let found = 0;
  let missing = 0;

  for (const item of PRIORITY_MANUALS) {
    process.stdout.write(`${item.label} ... `);
    try {
      const result = await fetchItem(item, force);
      manifest[item.id] = {
        brand: item.label,
        priority: true,
        ...result,
        fetchedAt: new Date().toISOString(),
      };
      saveManifest(manifest);
      if (result.status === "found") found += 1;
      else missing += 1;
      console.log(result.status, result.sourceUrl || result.supportPage || "");
    } catch (err) {
      missing += 1;
      console.log("error:", err.message);
    }
  }

  console.log(`\nPriority fetch done. Found: ${found}, Missing: ${missing}`);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
