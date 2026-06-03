/* eslint-disable no-console */
const fs = require("fs");
const path = require("path");

const BASE_URL = process.env.LAES_BOT_URL || "http://localhost:4000";
const inPath = path.join(__dirname, "test_results.json");
const data = JSON.parse(fs.readFileSync(inPath, "utf8"));

async function ask(question, attempt = 1) {
  const started = Date.now();
  const res = await fetch(`${BASE_URL}/api/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  const ms = Date.now() - started;
  if (!res.ok) {
    const txt = await res.text();
    const m = /Please try again in ([0-9.]+)s/.exec(txt);
    if (m && attempt < 5) {
      const waitMs = Math.ceil(parseFloat(m[1]) * 1000) + 3000;
      console.log(`  rate limited, waiting ${waitMs}ms (attempt ${attempt + 1})`);
      await new Promise((r) => setTimeout(r, waitMs));
      return ask(question, attempt + 1);
    }
    return { ok: false, status: res.status, ms, error: txt.slice(0, 500) };
  }
  return { ok: true, ms, ...(await res.json()) };
}

(async () => {
  for (const r of data.results) {
    if (r.ok) continue;
    console.log(`Retrying [${r.category}] ${r.question}`);
    const out = await ask(r.question);
    if (out.ok) {
      r.ok = true;
      r.ms = out.ms;
      r.answer = out.text;
      r.sources = (out.sources || []).map((s) => ({
        documentName: s.documentName,
        snippetHead: (s.snippet || "").replace(/\s+/g, " ").slice(0, 120),
      }));
      delete r.error;
      delete r.status;
      console.log(`  ok: ${(out.text || "").replace(/\s+/g, " ").slice(0, 200)}`);
    } else {
      console.log(`  still failing: ${out.error}`);
    }
    await new Promise((r) => setTimeout(r, 15_000));
  }
  data.summary.failures = data.results.filter((r) => !r.ok).length;
  const byCategory = {};
  for (const r of data.results) {
    const k = r.category;
    byCategory[k] = byCategory[k] || { total: 0, ok: 0, failures: 0 };
    byCategory[k].total += 1;
    if (r.ok) byCategory[k].ok += 1;
    else byCategory[k].failures += 1;
  }
  data.summary.byCategory = byCategory;
  const okResults = data.results.filter((r) => r.ok);
  if (okResults.length) {
    data.summary.avgMs = Math.round(
      okResults.reduce((a, b) => a + (b.ms || 0), 0) / okResults.length,
    );
  }
  fs.writeFileSync(inPath, JSON.stringify(data, null, 2));
  console.log(`Done. Failures now: ${data.summary.failures}`);
})();
