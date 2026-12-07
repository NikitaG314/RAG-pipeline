// Plain JS, no build step. All server text goes through esc() before it reaches innerHTML.
const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const fmt = (v, d = 2) => (v == null ? "–" : Number(v).toFixed(d));
const ms = (v) => (v == null ? "–" : v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`);
const usd = (v) => `$${Number(v || 0).toFixed(4)}`;

async function api(path, opts = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!res.ok) throw new Error((await res.json().catch(() => ({}))).detail || `${res.status} ${res.statusText}`);
  return res.json();
}

// Minimal markdown: escaped first, so only these tags can appear.
function md(text) {
  const lines = esc(text).split("\n");
  let html = "", list = null;
  const inline = (s) => s.replace(/`([^`]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/(^|\W)\*([^*]+)\*/g, "$1<i>$2</i>");
  const close = () => { if (list) { html += `</${list}>`; list = null; } };
  for (const line of lines) {
    const ul = line.match(/^\s*[-*]\s+(.*)/), ol = line.match(/^\s*\d+\.\s+(.*)/), h = line.match(/^#{1,4}\s+(.*)/);
    if (ul || ol) {
      const tag = ul ? "ul" : "ol";
      if (list !== tag) { close(); html += `<${tag}>`; list = tag; }
      html += `<li>${inline((ul || ol)[1])}</li>`;
    } else {
      close();
      if (h) html += `<p><b>${inline(h[1])}</b></p>`;
      else if (line.trim()) html += `<p>${inline(line)}</p>`;
    }
  }
  close();
  return html;
}

/* ---------- Navigation ---------- */
const loaders = { runs: loadRuns, metrics: loadMetrics };
document.querySelectorAll(".nav").forEach((btn) => btn.addEventListener("click", () => {
  document.querySelectorAll(".nav").forEach((b) => b.classList.toggle("active", b === btn));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${btn.dataset.view}`));
  loaders[btn.dataset.view]?.();
}));
document.querySelectorAll(".tab").forEach((tab) => tab.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t === tab));
  document.querySelectorAll(".tabpanel").forEach((p) => p.classList.toggle("active", p.id === `inspector-${tab.dataset.tab}`));
}));

/* ---------- Chat ---------- */
const history = [];
const input = $("#input");

function addMessage(role, html, cls = "") {
  $(".empty")?.remove();
  const el = document.createElement("div");
  el.className = `msg ${role} ${cls}`;
  el.innerHTML = html;
  $("#messages").append(el);
  el.scrollIntoView({ behavior: "smooth", block: "end" });
  return el;
}

function showInspector(data, el) {
  document.querySelectorAll(".msg.selected").forEach((m) => m.classList.remove("selected"));
  el.classList.add("selected");
  $("#inspector-sources").innerHTML = data.sources.length
    ? data.sources.map((s, i) => `<details class="source"${i === 0 ? " open" : ""}><summary><b>${i + 1}</b>${esc(s.source.split("/").slice(-2).join("/"))}</summary><pre>${esc(s.content)}</pre></details>`).join("")
    : `<p class="muted">No sources retrieved.</p>`;

  const t = data.trace;
  const fetchSpan = t.spans.find((s) => s.name === "rag.fetch_context")?.attributes || {};
  const stages = t.spans.filter((s) => s.name !== "rag.fetch_context");
  const t0 = new Date(t.started_at).getTime();
  $("#inspector-trace").innerHTML = `
    <dl class="kv">
      <dt>Total</dt><dd>${ms(t.duration_ms)}</dd>
      <dt>Tokens</dt><dd>${t.total_usage.total_tokens.toLocaleString()}</dd>
      <dt>Cost</dt><dd>${usd(t.total_usage.cost_usd)}</dd>
      <dt>Rewritten</dt><dd>${esc(fetchSpan.rewritten_query || "–")}</dd>
      <dt>Candidates</dt><dd>${fetchSpan.candidate_count ?? "–"} → ${fetchSpan.final_count ?? "–"}${fetchSpan.hybrid ? " (hybrid)" : ""}</dd>
      <dt>Trace ID</dt><dd><code>${esc(t.trace_id)}</code></dd>
    </dl>
    ${stages.map((s) => {
      const left = ((new Date(s.started_at).getTime() - t0) / t.duration_ms) * 100;
      const width = Math.max((s.duration_ms / t.duration_ms) * 100, 1);
      return `<div class="stage" title="${esc(s.status)}"><span>${esc(s.name.replace("rag.", ""))}</span>
        <div class="track"><div class="fill ${esc(s.status)}" style="left:${Math.min(left, 99)}%;width:${width}%"></div></div>
        <span class="ms">${ms(s.duration_ms)}</span></div>`;
    }).join("")}`;
}

async function send(text) {
  input.value = "";
  input.style.height = "";
  $("#send").disabled = true;
  addMessage("user", esc(text));
  const pending = addMessage("assistant", `<span class="typing"><span></span><span></span><span></span></span>`);
  try {
    const model = $("#model")?.value || null;
    const data = await api("/api/chat", { method: "POST", body: JSON.stringify({ message: text, history, model }) });
    history.push({ role: "user", content: text }, { role: "assistant", content: data.answer });
    pending.innerHTML = `${md(data.answer)}<div class="meta">${data.sources.length} sources · ${ms(data.trace.duration_ms)} · ${usd(data.trace.total_usage.cost_usd)}</div>`;
    pending.addEventListener("click", () => showInspector(data, pending));
    showInspector(data, pending);
  } catch (e) {
    pending.classList.add("error");
    pending.textContent = `Request failed: ${e.message}`;
  } finally {
    $("#send").disabled = false;
    input.focus();
  }
}

$("#composer").addEventListener("submit", (e) => { e.preventDefault(); const t = input.value.trim(); if (t) send(t); });
input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#composer").requestSubmit(); } });
input.addEventListener("input", () => { input.style.height = ""; input.style.height = `${input.scrollHeight}px`; });
document.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => send(c.textContent)));

/* ---------- Evaluate ---------- */
const tone = (v, good, warn) => (v == null ? "" : v >= good ? "good" : v >= warn ? "warn" : "bad");
const kpi = (label, value, cls = "") => `<div class="kpi ${cls}"><div class="label">${esc(label)}</div><div class="value">${value}</div></div>`;

function summaryHtml(s) {
  const cards = [];
  if (s.avg_mrr != null) cards.push(
    kpi("MRR", fmt(s.avg_mrr, 3), tone(s.avg_mrr, 0.9, 0.75)),
    kpi("nDCG@10", fmt(s.avg_ndcg, 3), tone(s.avg_ndcg, 0.9, 0.75)),
    kpi("Hit rate@10", `${fmt(s.avg_hit_rate * 100, 1)}%`, tone(s.avg_hit_rate, 0.9, 0.75)),
    kpi("Precision@10", fmt(s.avg_precision_at_k, 3), tone(s.avg_precision_at_k, 0.5, 0.3)),
    kpi("Keyword coverage", `${fmt(s.avg_keyword_coverage, 1)}%`, tone(s.avg_keyword_coverage, 90, 75)));
  if (s.avg_accuracy != null) for (const [k, l] of [["avg_accuracy", "Accuracy"], ["avg_completeness", "Completeness"], ["avg_relevance", "Relevance"], ["avg_faithfulness", "Faithfulness"]])
    cards.push(kpi(l, `${fmt(s[k])}<small class="muted">/5</small>`, tone(s[k], 4.5, 4)));
  cards.push(kpi("Latency p95", ms(s.latency_p95_ms)), kpi("Cost", usd(s.total_cost_usd)), kpi("Errors", s.error_count, s.error_count ? "bad" : "good"));

  const metric = s.avg_mrr != null ? ["avg_mrr", "MRR", 1] : ["avg_accuracy", "Accuracy", 5];
  const bars = Object.values(s.by_category).map((c) => `<div class="row"><span>${esc(c.category)}</span>
    <div class="track"><div class="fill" style="width:${((c[metric[0]] || 0) / metric[2]) * 100}%"></div></div>
    <span class="num">${fmt(c[metric[0]], 2)}</span></div>`).join("");
  return `<div class="kpis">${cards.join("")}</div>
    <div class="card bars" style="margin-top:16px"><h2>${metric[1]} by category</h2>${bars}</div>`;
}

let pollTimer;
async function pollJob() {
  const job = await api("/api/evals/job");
  $("#eval-progress").classList.remove("hidden");
  $("#eval-bar").style.width = job.total ? `${(job.done / job.total) * 100}%` : "0";
  $("#eval-status").textContent = job.running ? `Running… ${job.done}/${job.total || "?"} questions` : job.error ? `Failed: ${job.error}` : `Done: ${job.done} questions`;
  $("#eval-start").disabled = job.running;
  if (job.report) $("#eval-result").innerHTML = summaryHtml(job.report.summary);
  if (job.running) pollTimer = setTimeout(pollJob, 1000);
}

$("#eval-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const f = new FormData(e.target);
  const body = {
    mode: f.get("mode"),
    model: f.get("model") || null,
    tag: f.get("tag"),
    limit: f.get("limit") ? Number(f.get("limit")) : null,
  };
  $("#eval-result").innerHTML = "";
  try {
    await api("/api/evals", { method: "POST", body: JSON.stringify(body) });
    clearTimeout(pollTimer);
    pollJob();
  } catch (err) {
    $("#eval-progress").classList.remove("hidden");
    $("#eval-status").textContent = err.message;
  }
});

/* ---------- Runs ---------- */
// Lower is better for these; everything else is higher-is-better.
const LOWER_BETTER = ["latency", "cost", "tokens", "error", "fallback"];

async function loadRuns() {
  const runs = await api("/api/evals");
  const opts = runs.map((r) => `<option value="${esc(r.name)}">${esc(r.tag || r.name)} · ${esc(r.created_at.slice(0, 16).replace("T", " "))}</option>`).join("");
  $("#baseline").innerHTML = opts;
  $("#candidate").innerHTML = opts;
  if (runs.length > 1) $("#baseline").selectedIndex = 1;
  $("#runs-table").innerHTML = runs.length
    ? `<tr><th>Run</th><th>Mode</th><th>Hybrid</th><th class="num">Cases</th><th class="num">MRR</th><th class="num">Accuracy</th><th class="num">p95</th><th class="num">Cost</th></tr>` +
      runs.map((r) => `<tr><td>${esc(r.tag || r.name)}</td><td>${esc(r.config.mode)}</td><td>${r.config.hybrid ? "on" : "off"}</td>
        <td class="num">${r.summary.total_cases}</td><td class="num">${fmt(r.summary.avg_mrr, 3)}</td><td class="num">${fmt(r.summary.avg_accuracy)}</td>
        <td class="num">${ms(r.summary.latency_p95_ms)}</td><td class="num">${usd(r.summary.total_cost_usd)}</td></tr>`).join("")
    : `<tr><td class="muted">No saved runs yet. Start one from Evaluate.</td></tr>`;
}

$("#compare-btn").addEventListener("click", async () => {
  const b = $("#baseline").value, c = $("#candidate").value;
  if (!b || !c) return;
  const diff = await api(`/api/compare?baseline=${encodeURIComponent(b)}&candidate=${encodeURIComponent(c)}`);
  const rows = Object.entries(diff.metrics).map(([name, v]) => {
    const lower = LOWER_BETTER.some((w) => name.includes(w));
    const cls = !v.delta ? "" : (v.delta > 0) !== lower ? "up" : "down";
    return `<tr><td>${esc(name.replace(/^avg_/, ""))}</td><td class="num">${fmt(v.baseline, 4)}</td><td class="num">${fmt(v.candidate, 4)}</td>
      <td class="num ${cls}">${v.delta == null ? "–" : (v.delta > 0 ? "+" : "") + fmt(v.delta, 4)}</td></tr>`;
  }).join("");
  $("#compare-result").innerHTML = `<div class="card"><table><tr><th>Metric</th><th class="num">Baseline</th><th class="num">Candidate</th><th class="num">Δ</th></tr>${rows}</table></div>`;
});

/* ---------- Metrics ---------- */
let metricsTimer;
async function loadMetrics() {
  clearTimeout(metricsTimer);
  const { metrics: m, traces } = await api("/api/metrics");
  $("#kpis").innerHTML = [
    kpi("Queries", m.total_queries),
    kpi("Error rate", `${fmt(m.error_rate * 100, 1)}%`, m.error_count ? "bad" : "good"),
    kpi("Latency p50", ms(m.latency_p50_ms)),
    kpi("Latency p95", ms(m.latency_p95_ms)),
    kpi("Tokens", m.total_tokens.toLocaleString()),
    kpi("Cost", usd(m.total_cost_usd)),
    kpi("Rerank fallbacks", m.rerank_fallback_count, m.rerank_fallback_count ? "warn" : ""),
    kpi("Empty retrievals", m.empty_retrieval_count, m.empty_retrieval_count ? "warn" : ""),
  ].join("");
  const stages = Object.entries(m.stages);
  $("#stages-table").innerHTML = stages.length
    ? `<tr><th>Stage</th><th class="num">Count</th><th class="num">p50</th><th class="num">p95</th></tr>` +
      stages.map(([n, s]) => `<tr><td>${esc(n)}</td><td class="num">${s.count}</td><td class="num">${ms(s.p50_ms)}</td><td class="num">${ms(s.p95_ms)}</td></tr>`).join("")
    : `<tr><td class="muted">No queries yet.</td></tr>`;
  $("#traces-table").innerHTML = traces.length
    ? `<tr><th>Trace</th><th>Name</th><th>Status</th><th class="num">Duration</th><th class="num">Cost</th></tr>` +
      traces.map((t) => `<tr><td><code>${esc(t.trace_id.slice(0, 8))}</code></td><td>${esc(t.name)}</td><td>${esc(t.status)}</td>
        <td class="num">${ms(t.duration_ms)}</td><td class="num">${usd(t.total_usage.cost_usd)}</td></tr>`).join("")
    : `<tr><td class="muted">No traces yet.</td></tr>`;
  if ($("#view-metrics").classList.contains("active")) metricsTimer = setTimeout(loadMetrics, 5000);
}

// Populate available models (OpenAI, Groq, OpenRouter) and resume any running eval job.
api("/api/models").then((m) => {
  const opts = m.models.map((id) => `<option value="${esc(id)}"${id === m.default ? " selected" : ""}>${esc(id)}</option>`).join("");
  for (const sel of [$("#model"), $("#eval-model")]) {
    if (sel) sel.innerHTML = opts;
  }
}).catch(() => {});
api("/api/evals/job").then((j) => j.running && pollJob()).catch(() => {});
