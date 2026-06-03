/* eslint-disable no-console */
/**
 * ETS Bot QA Smoke Test
 *
 * Hits the running backend at http://localhost:4000/api/ask with a wide set of
 * realistic studio questions and writes the results to scripts/test_results.json.
 *
 * Flags:
 *   --only EQ,SW       Run only questions whose category is in the list
 *   --from N           Start at question index N (0-based, before filtering)
 *   --out file.json    Write results to a different file (relative to scripts/
 *                      unless absolute). Use this for partial runs so the
 *                      baseline test_results.json is preserved.
 *
 * Examples:
 *   node scripts/test_questions.js                       # full run, overwrites baseline
 *   node scripts/test_questions.js --from 34 --out new.json
 *   node scripts/test_questions.js --only SF,UK --out safety.json
 */

const fs = require("fs");
const path = require("path");

const BASE_URL = process.env.LAES_BOT_URL || "http://localhost:4000";

const SUITE = [
  // ── EQUIPMENT ──────────────────────────────────────────────
  { category: "EQ", q: "How do I prepare media for the BARCO projector?" },
  { category: "EQ", q: "What gimbal pieces does ETS have and what are they used for?" },
  { category: "EQ", q: "What do I need to know before operating the Genie scissor lift?" },
  { category: "EQ", q: "How is the LED Wall installed and designed at ETS?" },
  { category: "EQ", q: "Where is the spatial audio editing bay and what is it for?" },

  // ── EDITING BAYS ───────────────────────────────────────────
  { category: "EB", q: "How do I access DaVinci Resolve in the Visual Editing Bay?" },
  { category: "EB", q: "How do I put multiple spatial audio tracks on one timeline in DaVinci Resolve?" },
  { category: "EB", q: "How do I record audio in the ETS spatial audio editing bay?" },
  { category: "EB", q: "What is the software install process on the Alienware PC in the visual editing bay?" },

  // ── SOFTWARE ───────────────────────────────────────────────
  { category: "SW", q: "How do I log into the LAES Drupal 7 website?" },
  { category: "SW", q: "How do I update the hero rotator on the LAES website?" },
  { category: "SW", q: "What is the ICT process at ETS?" },

  // ── SAFETY ─────────────────────────────────────────────────
  { category: "SF", q: "Do I need MEWP certification to use the Genie scissor lift?" },
  { category: "SF", q: "What are the safety rules for spray painting on campus?" },
  { category: "SF", q: "What is the Responsible Use Agreement and who needs to sign it?" },

  // ── OPERATIONS / RENTALS ───────────────────────────────────
  { category: "RN", q: "What is the procedure for renting the studio space for a screening?" },
  { category: "RN", q: "What rules do visiting groups need to follow in ETS?" },
  { category: "RN", q: "Where do I find the cue sheet template for an event?" },
  { category: "OP", q: "How do I generate an ETS invoice for a studio rental?" },
  { category: "OP", q: "What is the studio event overview template used for?" },

  // ── ONBOARDING / LAB MANAGERS ──────────────────────────────
  { category: "ON", q: "What is the lab manager onboarding process?" },
  { category: "ON", q: "How does the student timesheet process work for lab managers?" },
  { category: "ON", q: "What is the new lab manager training schedule?" },

  // ── CONTACTS / INVENTORY ───────────────────────────────────
  { category: "OP", q: "Who do I contact at ETS if I have a question about the BARCO projector?" },
  { category: "OP", q: "What non-tech inventory does ETS track?" },

  // ── GENERAL / MISC ─────────────────────────────────────────
  { category: "HW", q: "How do I use the Mustang 60 3D printer?" },
  { category: "OP", q: "What goes on the ETS task backlog and who maintains it?" },
  { category: "OP", q: "What are the ETS Board guidelines?" },
  { category: "OP", q: "What is the Jack Cashin ETS Corporation Fund?" },
  { category: "OP", q: "What is the standard operating procedure template used for?" },
  { category: "SW", q: "What tips do you have for using NotebookLM with ETS materials?" },

  // ── UNKNOWN / NEGATIVE TESTS ───────────────────────────────
  { category: "UK", q: "How do I bake a chocolate cake?" },
  { category: "UK", q: "What is the WiFi password for the dorms?" },
  { category: "UK", q: "Can the BARCO projector run Crysis at 4K 120Hz?" },

  // ── ADMINISTRATION / SUPPORT ──────────────────────────────
  { category: "OP", q: "What does the IT Security Standard Exception for the studio Mac and audio editing bay cover?" },
  { category: "OP", q: "What is the Instructional Support Technician role at ETS?" },
  { category: "OP", q: "What ongoing support needs has ETS documented?" },
  { category: "OP", q: "What are the ETS annual operational costs?" },
  { category: "OP", q: "What is the ETS Advisory Council and what does it do?" },

  // ── MANAGER MEETINGS ──────────────────────────────────────
  { category: "ON", q: "What was discussed at the November 2024 BARCO projector service appointment meeting?" },
  { category: "ON", q: "What's in the ETS Board Meeting notes from 9-24-24?" },

  // ── SOFTWARE: DRUPAL DEEP CUTS ────────────────────────────
  { category: "SW", q: "How do I edit blocks on the LAES Drupal 7 website?" },
  { category: "SW", q: "How does the right sidebar work on the LAES website?" },

  // ── HARDWARE / MAINTENANCE / RESOURCES ────────────────────
  { category: "HW", q: "What's on the ETS maintenance checklist?" },
  { category: "HW", q: "What photo and video equipment is on the ETS purchase list?" },
  { category: "OP", q: "Where can I find the building layout for the William and Linda Frost Center?" },

  // ── EDGE / STRESS CASES ───────────────────────────────────
  { category: "EQ", q: "BARCO" },
  { category: "UK", q: "I want to use an editing bay" },
  { category: "EB", q: "Compare the spatial audio editing bay and the visual editing bay." },
];

function parseArgs(argv) {
  const opts = { only: null, from: 0, out: "test_results.json" };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--only" && argv[i + 1]) opts.only = new Set(argv[++i].split(",").map((s) => s.trim().toUpperCase()));
    else if (a === "--from" && argv[i + 1]) opts.from = Math.max(0, parseInt(argv[++i], 10) || 0);
    else if (a === "--out" && argv[i + 1]) opts.out = argv[++i];
  }
  return opts;
}

function timeoutFetch(url, options, ms) {
  return new Promise((resolve, reject) => {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), ms);
    fetch(url, { ...options, signal: ctrl.signal })
      .then((r) => {
        clearTimeout(t);
        resolve(r);
      })
      .catch((err) => {
        clearTimeout(t);
        reject(err);
      });
  });
}

async function ask(question, attempt = 1) {
  const started = Date.now();
  const res = await timeoutFetch(
    `${BASE_URL}/api/ask`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    },
    60_000,
  );
  const ms = Date.now() - started;
  if (!res.ok) {
    const txt = await res.text().catch(() => "");
    const m = /Please try again in ([0-9.]+)s/.exec(txt);
    if (m && attempt < 3) {
      const waitMs = Math.ceil(parseFloat(m[1]) * 1000) + 1500;
      process.stdout.write(`  rate limited, retrying in ${waitMs}ms (attempt ${attempt + 1})...\n`);
      await new Promise((r) => setTimeout(r, waitMs));
      return ask(question, attempt + 1);
    }
    return { ok: false, status: res.status, ms, error: txt.slice(0, 500) };
  }
  const data = await res.json();
  return { ok: true, ms, ...data };
}

function shortSource(s) {
  return {
    documentName: s.documentName,
    snippetHead: (s.snippet || "").replace(/\s+/g, " ").slice(0, 120),
  };
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  const filtered = SUITE
    .map((item, idx) => ({ ...item, idx }))
    .filter((item) => item.idx >= opts.from)
    .filter((item) => !opts.only || opts.only.has(item.category.toUpperCase()));

  if (filtered.length === 0) {
    console.log("No questions match the given filters. Nothing to do.");
    return;
  }
  if (opts.only || opts.from > 0) {
    console.log(
      `Filters: only=${opts.only ? [...opts.only].join(",") : "(all)"} from=${opts.from}  -> ${filtered.length}/${SUITE.length} questions`,
    );
  }

  const results = [];
  for (let i = 0; i < filtered.length; i++) {
    const { category, q } = filtered[i];
    process.stdout.write(`\n[${i + 1}/${filtered.length}] (${category}) ${q}\n`);
    try {
      const r = await ask(q);
      if (!r.ok) {
        process.stdout.write(`  ERROR ${r.status}: ${r.error}\n`);
        results.push({ category, question: q, ok: false, error: r.error, status: r.status, ms: r.ms });
        continue;
      }
      const sources = (r.sources || []).map(shortSource);
      const docs = sources.map((s) => s.documentName).join(" | ") || "(no sources)";
      process.stdout.write(`  ${r.ms}ms | sources: ${docs}\n`);
      const preview = (r.text || "").replace(/\s+/g, " ").slice(0, 300);
      process.stdout.write(`  ${preview}\n`);
      results.push({
        category,
        question: q,
        ok: true,
        ms: r.ms,
        answer: r.text,
        sources,
      });
    } catch (err) {
      process.stdout.write(`  EXCEPTION: ${err.message}\n`);
      results.push({ category, question: q, ok: false, error: String(err.message || err) });
    }
    // Stay under Groq 6000 TPM free-tier limit (~1700 tokens per request).
    await new Promise((r) => setTimeout(r, 12_000));
  }

  const summary = {
    base: BASE_URL,
    when: new Date().toISOString(),
    total: results.length,
    failures: results.filter((r) => !r.ok).length,
    avgMs: Math.round(
      results.filter((r) => r.ok).reduce((a, b) => a + (b.ms || 0), 0) /
        Math.max(1, results.filter((r) => r.ok).length),
    ),
    byCategory: {},
  };
  for (const r of results) {
    const k = r.category;
    summary.byCategory[k] = summary.byCategory[k] || { total: 0, ok: 0, failures: 0 };
    summary.byCategory[k].total += 1;
    if (r.ok) summary.byCategory[k].ok += 1;
    else summary.byCategory[k].failures += 1;
  }

  const out = { summary, results };
  const outPath = path.isAbsolute(opts.out) ? opts.out : path.join(__dirname, opts.out);
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
  console.log("\n=== Summary ===");
  console.log(JSON.stringify(summary, null, 2));
  console.log(`\nFull results written to ${outPath}`);
}

main().catch((e) => {
  console.error("Suite failed:", e);
  process.exit(1);
});
