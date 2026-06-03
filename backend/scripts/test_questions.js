/* eslint-disable no-console */
/**
 * ETS Bot QA Smoke Test
 *
 * Hits the running backend at http://localhost:4000/api/ask with a wide set of
 * realistic studio questions and writes the results to scripts/test_results.json.
 *
 * Run:  node scripts/test_questions.js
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
];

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
  const results = [];
  for (let i = 0; i < SUITE.length; i++) {
    const { category, q } = SUITE[i];
    process.stdout.write(`\n[${i + 1}/${SUITE.length}] (${category}) ${q}\n`);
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
  const outPath = path.join(__dirname, "test_results.json");
  fs.writeFileSync(outPath, JSON.stringify(out, null, 2));
  console.log("\n=== Summary ===");
  console.log(JSON.stringify(summary, null, 2));
  console.log(`\nFull results written to ${outPath}`);
}

main().catch((e) => {
  console.error("Suite failed:", e);
  process.exit(1);
});
