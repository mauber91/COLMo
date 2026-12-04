const state = {
  mode: "adaptive",
  docs: [],
  samples: [],
  config: null,
  catalog: null,
  selectedRunId: null,
  runsFilter: "",
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

function esc(str) {
  return String(str ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

function fmtUsd(val) {
  const n = Number(val || 0);
  if (n === 0) return "$0.0000";
  if (Math.abs(n) < 0.01) return `$${n.toFixed(5)}`;
  return `$${n.toFixed(4)}`;
}

function fmtMs(val) {
  const n = Number(val || 0);
  return n >= 1000 ? `${(n / 1000).toFixed(2)}s` : `${Math.round(n)}ms`;
}

function approxTokens(text) {
  return Math.max(1, Math.round((text || "").trim().split(/\s+/).filter(Boolean).length * 1.33));
}

function toast(msg) {
  const el = $("#toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => el.classList.add("hidden"), 2800);
}

// Navigation
$$(".nav-item").forEach((btn) => {
  btn.addEventListener("click", () => {
    const view = btn.dataset.view;
    $$(".nav-item").forEach((b) => b.classList.toggle("active", b === btn));
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
    if (view === "runs") loadRuns();
    if (view === "economics") loadAnalytics();
    if (view === "models") loadModelsView();
  });
});

// Mode pills
$$("#mode-pills .pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.mode = btn.dataset.mode;
    $$("#mode-pills .pill").forEach((b) => b.classList.toggle("active", b === btn));
  });
});

// Policy slider readouts
$("#pol-conf").addEventListener("input", (e) => { $("#val-conf").textContent = Number(e.target.value).toFixed(2); });
$("#pol-sem").addEventListener("input", (e) => { $("#val-sem").textContent = Number(e.target.value).toFixed(2); });

function getPolicyPayload() {
  return {
    confidence_threshold: Number($("#pol-conf").value),
    semantic_verify_below: Number($("#pol-sem").value),
    max_local_retries: Number($("#pol-retries").value),
    max_escalations: Number($("#pol-escalations").value),
    enable_semantic_verification: $("#pol-semantic-enabled").checked,
    escalate_on_failure: $("#pol-escalate-enabled").checked,
  };
}

// Document management
function renderDocs() {
  const list = $("#doc-list");
  $("#doc-count").textContent = String(state.docs.length);
  const totalTok = state.docs.reduce((acc, d) => acc + (d.tokens || approxTokens(d.text)), 0);
  $("#total-doc-tokens").textContent = `${totalTok.toLocaleString()} source tokens`;

  if (!state.docs.length) {
    list.innerHTML = `<div class="empty-state">No documents attached yet. Click a sample workspace above, upload files, or click <strong>+ Add Doc</strong>.</div>`;
    return;
  }

  list.innerHTML = state.docs
    .map(
      (doc, idx) => `
      <div class="doc-card" data-idx="${idx}">
        <div class="doc-card-head">
          <span class="badge badge-system">${esc(doc.document_id)}</span>
          <input class="doc-title-input" value="${esc(doc.title || doc.document_id)}" data-idx="${idx}" />
          <span class="mono muted">${(doc.tokens || approxTokens(doc.text)).toLocaleString()} tok</span>
          <button class="btn btn-ghost btn-remove-doc" data-idx="${idx}">Remove</button>
        </div>
        <textarea class="doc-text-input" data-idx="${idx}">${esc(doc.text)}</textarea>
      </div>`
    )
    .join("");

  $$(".doc-title-input").forEach((inp) => {
    inp.addEventListener("input", (e) => {
      state.docs[Number(e.target.dataset.idx)].title = e.target.value;
    });
  });
  $$(".doc-text-input").forEach((inp) => {
    inp.addEventListener("input", (e) => {
      const idx = Number(e.target.dataset.idx);
      state.docs[idx].text = e.target.value;
      state.docs[idx].tokens = approxTokens(e.target.value);
      const total = state.docs.reduce((acc, d) => acc + (d.tokens || 0), 0);
      $("#total-doc-tokens").textContent = `${total.toLocaleString()} source tokens`;
    });
  });
  $$(".btn-remove-doc").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      state.docs.splice(Number(e.target.dataset.idx), 1);
      renderDocs();
    });
  });
}

$("#btn-add-doc").addEventListener("click", () => {
  const n = state.docs.length + 1;
  state.docs.push({
    document_id: `doc-${n}`,
    title: `Document ${n}`,
    text: "",
    tokens: 0,
  });
  renderDocs();
});

$("#file-upload-input").addEventListener("change", async (e) => {
  const files = Array.from(e.target.files || []);
  if (!files.length) return;
  const form = new FormData();
  files.forEach((f) => form.append("files", f));
  try {
    const res = await fetch("/api/upload", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Upload failed");
    state.docs.push(...data.documents);
    renderDocs();
    toast(`Loaded ${data.documents.length} file(s)`);
  } catch (err) {
    toast(`Upload error: ${err.message}`);
  } finally {
    e.target.value = "";
  }
});

// Samples
async function loadSamples() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  state.samples = data.samples || [];
  const bar = $("#sample-bar");
  bar.innerHTML = `<span class="sample-label">Quick Workspaces:</span>` +
    state.samples
      .map(
        (s) =>
          `<button class="sample-chip" data-sample="${esc(s.id)}">${esc(s.title)} · <span class="mono">${s.documents.length} docs</span></button>`
      )
      .join("");
  $$(".sample-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const sample = state.samples.find((s) => s.id === chip.dataset.sample);
      if (!sample) return;
      $("#question-input").value = sample.question;
      state.docs = sample.documents.map((d) => ({ ...d }));
      renderDocs();
      toast(`Loaded "${sample.title}"`);
    });
  });
  // Preload first sample for immediate zero-friction experience
  if (state.samples.length && !state.docs.length) {
    const first = state.samples[0];
    $("#question-input").value = first.question;
    state.docs = first.documents.map((d) => ({ ...d }));
    renderDocs();
  }
}

// Streaming Orchestration Execution
function appendTimelineEvent(ev) {
  const container = $("#pipeline-timeline");
  if (container.querySelector(".empty-state")) container.innerHTML = "";
  const tier = ev.tier || "system";
  const badgeClass =
    tier === "cloud" ? "badge-cloud" : tier === "local" ? "badge-local" : "badge-system";
  const statusClass =
    ev.status === "warning" ? "status-warning" : ev.status === "failed" ? "status-failed" : "";
  const row = document.createElement("div");
  row.className = `timeline-item tier-${tier} ${statusClass}`;
  row.innerHTML = `
    <span class="badge ${badgeClass}">${esc(tier)} · ${esc(ev.stage)}</span>
    <div>${esc(ev.message)}</div>
    <span class="mono muted">${fmtMs(ev.elapsed_ms)}</span>
  `;
  container.appendChild(row);
}

function renderResult(result) {
  $("#compare-panel").classList.add("hidden");
  $("#result-panel").classList.remove("hidden");
  $("#result-run-id").textContent = `${result.run_id} · ${result.mode}`;

  const econ = result.economics || {};
  const savingsClass = econ.estimated_savings_pct > 0 ? "good" : "";
  const escClass = econ.escalations > 0 ? "warn" : "";
  $("#result-kpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Actual Cost</div>
      <div class="kpi-value">${fmtUsd(econ.total_cost_usd)}</div>
      <div class="kpi-sub">vs ${fmtUsd(econ.estimated_cloud_only_cost_usd)} cloud-only</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Est. Savings</div>
      <div class="kpi-value ${savingsClass}">${Number(econ.estimated_savings_pct || 0).toFixed(1)}%</div>
      <div class="kpi-sub">${fmtUsd(econ.estimated_savings_usd)} saved</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Cloud Offload</div>
      <div class="kpi-value good">${Number(econ.cloud_tokens_offloaded_pct || 0).toFixed(1)}%</div>
      <div class="kpi-sub">${econ.cloud_input_tokens || 0} cloud in tok</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Interventions</div>
      <div class="kpi-value ${escClass}">${econ.escalations || 0} esc / ${econ.retries || 0} retry</div>
      <div class="kpi-sub">${fmtMs(econ.total_latency_ms)} total</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Boundary Audit</div>
      <div class="kpi-value">${econ.cloud_full_source_bytes_sent || 0} B</div>
      <div class="kpi-sub">full-doc bytes to cloud</div>
    </div>
  `;

  $("#result-answer").textContent = result.answer || result.error || "No answer returned.";

  const citations = result.citations || [];
  $("#citations-count").textContent = String(citations.length);
  $("#result-citations").innerHTML = citations.length
    ? citations
        .map(
          (c) => `
          <div class="citation-card">
            <div class="citation-head">
              <span class="badge badge-local">${esc(c.document_id)}</span>
              <span class="mono muted">${esc(c.chunk_id || "document")}</span>
            </div>
            ${c.evidence_text ? `<p class="citation-quote">"${esc(c.evidence_text)}"</p>` : ""}
          </div>`
        )
        .join("")
    : `<div class="muted">No verified citations returned for this run.</div>`;

  const outcomes = result.subtask_outcomes || [];
  $("#subtasks-section").classList.toggle("hidden", outcomes.length === 0);
  $("#result-subtasks").innerHTML = outcomes
    .map((o) => {
      const badgeMap = {
        verified_local: ["badge-local", "VERIFIED LOCAL"],
        retried_local: ["badge-local", "RETRIED LOCAL"],
        escalated_cloud: ["badge-warn", "ESCALATED TO CLOUD"],
        failed: ["badge-danger", "FAILED"],
      };
      const [cls, label] = badgeMap[o.status] || ["badge-system", o.status];
      return `
        <div class="subtask-card">
          <div class="subtask-head">
            <div>
              <span class="mono"><strong>${esc(o.subtask_id)}</strong></span>
              <span class="muted">· ${esc(o.document_ids.join(", "))}</span>
            </div>
            <span class="badge ${cls}">${label}</span>
          </div>
          <div style="font-size:12px;color:var(--text-dim);margin-bottom:6px;">${esc(o.instruction)}</div>
          <div style="font-size:13px;">${esc(o.finding?.answer || o.error || "")}</div>
          <div class="mono muted" style="margin-top:6px;">
            conf=${Number(o.finding?.confidence || 0).toFixed(2)} · attempts=${o.attempts} · valid_citations=${o.valid_citations?.length || 0}
            ${o.escalation_reason ? ` · reason: ${esc(o.escalation_reason)}` : ""}
          </div>
        </div>`;
    })
    .join("");
}

$("#btn-run").addEventListener("click", async () => {
  const question = $("#question-input").value.trim();
  const docs = state.docs.filter((d) => d.text && d.text.trim());
  if (!question) return toast("Enter a question first.");
  if (!docs.length) return toast("Add at least one non-empty document.");

  $("#btn-run").disabled = true;
  $("#btn-compare").disabled = true;
  $("#pipeline-status").textContent = "Streaming…";
  $("#pipeline-timeline").innerHTML = "";

  try {
    const res = await fetch("/api/execute/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        documents: docs.map((d) => ({ document_id: d.document_id, title: d.title, text: d.text })),
        mode: state.mode,
        policy: getPolicyPayload(),
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let currentEvent = "message";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\n");
      buffer = lines.pop() || "";
      for (const line of lines) {
        if (line.startsWith("event:")) {
          currentEvent = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          const payload = JSON.parse(line.slice(5).trim());
          if (currentEvent === "stage") {
            appendTimelineEvent(payload);
          } else if (currentEvent === "result") {
            renderResult(payload);
            $("#pipeline-status").textContent = payload.status === "completed" ? "Completed" : "Failed";
          } else if (currentEvent === "error") {
            toast(`Execution error: ${payload.error}`);
            $("#pipeline-status").textContent = "Error";
          }
        }
      }
    }
  } catch (err) {
    toast(`Run failed: ${err.message}`);
    $("#pipeline-status").textContent = "Failed";
  } finally {
    $("#btn-run").disabled = false;
    $("#btn-compare").disabled = false;
  }
});

// Side-by-side Compare
$("#btn-compare").addEventListener("click", async () => {
  const question = $("#question-input").value.trim();
  const docs = state.docs.filter((d) => d.text && d.text.trim());
  if (!question || !docs.length) return toast("Provide a question and at least one document.");

  $("#btn-run").disabled = true;
  $("#btn-compare").disabled = true;
  $("#pipeline-status").textContent = "Comparing 3 modes…";
  $("#pipeline-timeline").innerHTML = `<div class="timeline-item tier-cloud"><span class="badge badge-cloud">COMPARE</span><div>Running Adaptive, Local-Only, and Cloud-Only concurrently on the same task…</div><span class="mono muted">…</span></div>`;

  try {
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question,
        documents: docs.map((d) => ({ document_id: d.document_id, title: d.title, text: d.text })),
        modes: ["adaptive", "local_only", "cloud_only"],
        policy: getPolicyPayload(),
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Compare failed");
    const results = data.results || [];
    $("#result-panel").classList.add("hidden");
    $("#compare-panel").classList.remove("hidden");
    $("#compare-grid").innerHTML = results
      .map((r) => {
        const e = r.economics || {};
        const badge =
          r.mode === "adaptive" ? "badge-local" : r.mode === "cloud_only" ? "badge-cloud" : "badge-system";
        return `
          <div class="compare-card">
            <div class="panel-header">
              <span class="badge ${badge}">${esc(r.mode)}</span>
              <span class="mono" style="color:var(--local)">${Number(e.estimated_savings_pct || 0).toFixed(1)}% saved</span>
            </div>
            <div class="compare-metrics">
              <div>Cost: <strong>${fmtUsd(e.total_cost_usd)}</strong></div>
              <div>Latency: <strong>${fmtMs(e.total_latency_ms)}</strong></div>
              <div>Offload: <strong>${Number(e.cloud_tokens_offloaded_pct || 0).toFixed(0)}%</strong></div>
              <div>Citations: <strong>${(r.citations || []).length}</strong></div>
              <div>Escalations: <strong>${e.escalations || 0}</strong></div>
              <div>Cloud In: <strong>${e.cloud_input_tokens || 0}</strong></div>
            </div>
            <div class="compare-answer">${esc(r.answer || r.error || "")}</div>
          </div>`;
      })
      .join("");
    $("#pipeline-status").textContent = "Comparison complete";
    $("#pipeline-timeline").innerHTML = `<div class="timeline-item tier-local"><span class="badge badge-local">DONE</span><div>Completed side-by-side comparison across ${results.length} modes and saved all runs to SQLite.</div><span class="mono muted">ok</span></div>`;
  } catch (err) {
    toast(`Compare failed: ${err.message}`);
  } finally {
    $("#btn-run").disabled = false;
    $("#btn-compare").disabled = false;
  }
});

// Traces & Runs View
$$("#runs-filter-pills .pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    state.runsFilter = btn.dataset.filter || "";
    $$("#runs-filter-pills .pill").forEach((b) => b.classList.toggle("active", b === btn));
    loadRuns();
  });
});
$("#btn-refresh-runs").addEventListener("click", loadRuns);

async function loadRuns() {
  const qs = state.runsFilter ? `?mode=${encodeURIComponent(state.runsFilter)}` : "";
  const res = await fetch(`/api/runs${qs}`);
  const data = await res.json();
  const runs = data.runs || [];
  const list = $("#runs-list");
  if (!runs.length) {
    list.innerHTML = `<div class="empty-state">No runs recorded yet. Execute a task from the Orchestrate workbench.</div>`;
    return;
  }
  list.innerHTML = runs
    .map(
      (r) => `
      <div class="run-row ${state.selectedRunId === r.run_id ? "selected" : ""}" data-run="${esc(r.run_id)}">
        <div class="run-row-top">
          <span class="badge ${r.mode === "adaptive" ? "badge-local" : r.mode === "cloud_only" ? "badge-cloud" : "badge-system"}">${esc(r.mode)}</span>
          <span class="mono" style="color:var(--local)">${Number(r.estimated_savings_pct).toFixed(1)}% saved</span>
        </div>
        <div class="run-row-q">${esc(r.question)}</div>
        <div class="run-row-meta">
          <span>${fmtUsd(r.total_cost_usd)}</span>
          <span>${fmtMs(r.total_latency_ms)}</span>
          <span>${r.escalations} esc</span>
          <span>${r.citations_count} cit</span>
        </div>
      </div>`
    )
    .join("");

  $$(".run-row").forEach((row) => {
    row.addEventListener("click", () => inspectRun(row.dataset.run));
  });
}

async function inspectRun(runId) {
  state.selectedRunId = runId;
  $$(".run-row").forEach((r) => r.classList.toggle("selected", r.dataset.run === runId));
  const res = await fetch(`/api/runs/${encodeURIComponent(runId)}`);
  if (!res.ok) return;
  const run = await res.json();
  const trace = run.trace || [];
  const maxLat = Math.max(1, ...trace.map((e) => Number(e.latency_ms || 0)));

  $("#trace-detail-panel").innerHTML = `
    <div class="panel-header">
      <div>
        <h2>${esc(run.question)}</h2>
        <div class="mono muted">${esc(run.run_id)} · ${esc(run.mode)} · cloud=${esc(run.cloud_model)} · local=${esc(run.local_model)}</div>
      </div>
      <button class="btn btn-ghost" id="btn-delete-run">Delete Run</button>
    </div>
    <div class="answer-box">${esc(run.answer || run.error || "")}</div>
    <h3 style="margin:6px 0 0;font-size:12px;text-transform:uppercase;color:var(--text-muted)">Trace Waterfall (${trace.length} events)</h3>
    <div style="overflow-x:auto">
      <table class="trace-table">
        <thead>
          <tr>
            <th>Tier</th>
            <th>Operation</th>
            <th>Subtask</th>
            <th>Model</th>
            <th>Tokens (in/out)</th>
            <th>Cost</th>
            <th>Latency</th>
            <th>Boundary (Full Doc B)</th>
          </tr>
        </thead>
        <tbody>
          ${trace
            .map((e) => {
              const pct = Math.max(4, Math.round((Number(e.latency_ms || 0) / maxLat) * 100));
              const badgeCls = e.tier === "cloud" ? "badge-cloud" : e.tier === "local" ? "badge-local" : "badge-system";
              const fullBytes = e.payload?.full_source_bytes_sent ?? 0;
              return `
                <tr>
                  <td><span class="badge ${badgeCls}">${esc(e.tier)}</span></td>
                  <td class="mono">${esc(e.event_type)}</td>
                  <td class="mono muted">${esc(e.subtask_id || "—")}</td>
                  <td class="mono">${esc(e.model || "system")}</td>
                  <td class="mono">${e.input_tokens} / ${e.output_tokens}</td>
                  <td class="mono">${fmtUsd(e.estimated_cost_usd)}</td>
                  <td class="mono">
                    <span class="latency-bar-wrap"><span class="latency-bar-fill ${e.tier === "local" ? "local" : ""}" style="width:${pct}%"></span></span>
                    ${fmtMs(e.latency_ms)}
                  </td>
                  <td class="mono ${fullBytes > 0 && e.tier === "cloud" ? "muted" : ""}">${fullBytes} B</td>
                </tr>`;
            })
            .join("")}
        </tbody>
      </table>
    </div>
  `;

  $("#btn-delete-run").addEventListener("click", async () => {
    await fetch(`/api/runs/${encodeURIComponent(runId)}`, { method: "DELETE" });
    state.selectedRunId = null;
    $("#trace-detail-panel").innerHTML = `<div class="empty-state">Run deleted.</div>`;
    loadRuns();
    toast("Deleted run");
  });
}

// Economics View
$("#gpu-rate-slider").addEventListener("input", (e) => {
  const rate = Number(e.target.value);
  $("#gpu-rate-label").textContent = `$${rate.toFixed(2)}/hr`;
  loadAnalytics(rate);
});

async function loadAnalytics(gpuRateOverride) {
  const rate = gpuRateOverride !== undefined ? gpuRateOverride : Number($("#gpu-rate-slider").value);
  const res = await fetch(`/api/analytics?gpu_hour_cost=${rate}`);
  const a = await res.json();

  $("#econ-kpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Total Runs</div>
      <div class="kpi-value">${a.total_runs}</div>
      <div class="kpi-sub">Persisted in local SQLite</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Net Savings vs Cloud-Only</div>
      <div class="kpi-value good">${Number(a.avg_savings_pct).toFixed(1)}%</div>
      <div class="kpi-sub">${fmtUsd(a.total_savings_usd)} saved total</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Avg Cloud Token Offload</div>
      <div class="kpi-value good">${Number(a.avg_cloud_offload_pct).toFixed(1)}%</div>
      <div class="kpi-sub">Processed by local small models</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Escalation Rate</div>
      <div class="kpi-value warn">${Number(a.escalation_rate_pct).toFixed(1)}%</div>
      <div class="kpi-sub">${a.total_escalations} esc · ${a.total_retries} retries</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Mean End-to-End Latency</div>
      <div class="kpi-value">${fmtMs(a.avg_latency_ms)}</div>
      <div class="kpi-sub">At $${rate.toFixed(2)}/GPU-hr</div>
    </div>
  `;

  const modes = Object.entries(a.by_mode || {});
  $("#econ-mode-table").innerHTML = modes.length
    ? `<table class="trace-table">
        <thead><tr><th>Mode</th><th>Runs</th><th>Avg Cost</th><th>Savings</th><th>Offload</th><th>Avg Latency</th></tr></thead>
        <tbody>${modes
          .map(
            ([m, v]) => `<tr>
              <td><span class="badge ${m === "adaptive" ? "badge-local" : "badge-system"}">${esc(m)}</span></td>
              <td class="mono">${v.runs}</td>
              <td class="mono">${fmtUsd(v.avg_cost_usd)}</td>
              <td class="mono" style="color:var(--local)">${v.savings_pct}%</td>
              <td class="mono">${v.avg_offload_pct}%</td>
              <td class="mono">${fmtMs(v.avg_latency_ms)}</td>
            </tr>`
          )
          .join("")}</tbody>
      </table>`
    : `<div class="empty-state">Run at least one task to populate mode economics.</div>`;

  const series = a.recent_series || [];
  const maxCost = Math.max(0.00001, ...series.map((s) => Math.max(s.cloud_only_cost_usd, s.total_cost_usd)));
  $("#econ-bars").innerHTML = series.length
    ? series
        .map((s) => {
          const cfPct = Math.round((s.cloud_only_cost_usd / maxCost) * 100);
          const actPct = Math.round((s.total_cost_usd / maxCost) * 100);
          return `
            <div class="econ-bar-item">
              <div class="econ-bar-head">
                <span class="truncate" style="max-width:60%"><strong>${esc(s.mode)}</strong> · ${esc(s.question)}</span>
                <span class="mono">${fmtUsd(s.total_cost_usd)} <span class="muted">/ ${fmtUsd(s.cloud_only_cost_usd)}</span></span>
              </div>
              <div class="bar-track">
                <div class="bar-cf" style="width:${cfPct}%"></div>
                <div class="bar-actual" style="width:${actPct}%"></div>
              </div>
            </div>`;
        })
        .join("")
    : `<div class="empty-state">No run cost data yet.</div>`;
}

// Models & Gateway View
async function loadConfigAndHealth() {
  const [cfgRes, catRes] = await Promise.all([
    fetch("/api/config"),
    fetch("/api/providers/catalog"),
  ]);
  state.config = await cfgRes.json();
  state.catalog = await catRes.json();
  updateSidebarStatus();
  populateConfigForm();
  renderGatewaySnippet();
}

function updateSidebarStatus() {
  if (!state.config) return;
  $("#status-cloud-model").textContent = state.config.cloud.model;
  $("#status-local-model").textContent = state.config.local.model;
  const isDemo = state.config.cloud.provider === "demo" || state.config.local.provider === "demo";
  $("#status-mode-label").textContent = isDemo
    ? "Interactive Demo Mode · Ready"
    : `${state.config.cloud.provider} + ${state.config.local.runtime} · Live`;
  $("#gpu-rate-slider").value = String(state.config.local.gpu_hour_cost ?? 0.5);
  $("#gpu-rate-label").textContent = `$${Number(state.config.local.gpu_hour_cost ?? 0.5).toFixed(2)}/hr`;
}

function populateConfigForm() {
  if (!state.config || !state.catalog) return;
  const presetSel = $("#cfg-cloud-preset");
  presetSel.innerHTML = `<option value="">— Choose a SOTA Cloud Preset —</option>` +
    state.catalog.cloud_presets
      .map((p) => `<option value="${esc(p.id)}">${esc(p.label)} ($${p.input_cost_per_1m}/$${p.output_cost_per_1m})</option>`)
      .join("");

  const c = state.config.cloud;
  const l = state.config.local;
  $("#cfg-cloud-provider").value = c.provider;
  $("#cfg-cloud-model").value = c.model;
  $("#cfg-cloud-key-env").value = c.api_key_env || "";
  $("#cfg-cloud-base-url").value = c.base_url || "";
  $("#cfg-cloud-in-cost").value = c.input_cost_per_1m;
  $("#cfg-cloud-out-cost").value = c.output_cost_per_1m;

  $("#cfg-local-provider").value = l.provider;
  $("#cfg-local-runtime").value = l.runtime;
  $("#cfg-local-model").value = l.model;
  $("#cfg-local-base-url").value = l.base_url;
  $("#cfg-local-gpu-cost").value = l.gpu_hour_cost;

  renderCloudCreds(state.catalog.cloud_credentials || []);
}

function renderCloudCreds(creds) {
  $("#cloud-creds-badges").innerHTML = creds
    .map(
      (cr) =>
        `<span class="badge ${cr.configured ? "badge-local" : "badge-system"}">${esc(cr.api_key_env)}: ${cr.configured ? "SET" : "UNSET"}</span>`
    )
    .join("");
}

$("#cfg-cloud-preset").addEventListener("change", (e) => {
  const preset = (state.catalog?.cloud_presets || []).find((p) => p.id === e.target.value);
  if (!preset) return;
  $("#cfg-cloud-provider").value = preset.provider;
  $("#cfg-cloud-model").value = preset.id;
  $("#cfg-cloud-key-env").value = preset.api_key_env;
  $("#cfg-cloud-base-url").value = preset.base_url || "";
  $("#cfg-cloud-in-cost").value = preset.input_cost_per_1m;
  $("#cfg-cloud-out-cost").value = preset.output_cost_per_1m;
});

async function loadModelsView() {
  await loadConfigAndHealth();
  await probeLocalRuntimes();
}

async function probeLocalRuntimes() {
  $("#probe-results").innerHTML = `<div class="muted">Probing Ollama, LM Studio, vLLM, and MLX…</div>`;
  try {
    const res = await fetch("/api/providers/probe");
    const data = await res.json();
    renderCloudCreds(data.cloud_credentials || []);
    const runtimes = data.local_runtimes || [];
    $("#probe-results").innerHTML = runtimes
      .map((rt) => {
        const modelsHtml = rt.models?.length
          ? rt.models
              .slice(0, 8)
              .map(
                (m) =>
                  `<button class="btn btn-secondary btn-sm btn-use-local" data-runtime="${esc(rt.runtime)}" data-url="${esc(rt.base_url)}" data-model="${esc(m)}">Use ${esc(m)}</button>`
              )
              .join("")
          : rt.reachable
            ? `<span class="muted">Reachable, no models loaded yet.</span>`
            : `<span class="muted">${esc(rt.base_url)} (${esc(rt.error || "offline")})</span>`;
        return `
          <div class="probe-card">
            <div class="probe-head">
              <strong>${esc(rt.label)}</strong>
              <span class="badge ${rt.reachable ? "badge-local" : "badge-system"}">${rt.reachable ? `ONLINE · ${rt.latency_ms}ms` : "OFFLINE"}</span>
            </div>
            <div class="probe-models">${modelsHtml}</div>
          </div>`;
      })
      .join("");

    $$(".btn-use-local").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#cfg-local-provider").value = "openai_compatible";
        $("#cfg-local-runtime").value = btn.dataset.runtime;
        $("#cfg-local-base-url").value = btn.dataset.url;
        $("#cfg-local-model").value = btn.dataset.model;
        toast(`Selected local model ${btn.dataset.model} — click Save Configuration`);
      });
    });
  } catch (err) {
    $("#probe-results").innerHTML = `<div class="muted">Probe failed: ${esc(err.message)}</div>`;
  }
}

$("#btn-probe").addEventListener("click", probeLocalRuntimes);

$("#btn-save-config").addEventListener("click", async () => {
  if (!state.config) return;
  const updated = structuredClone(state.config);
  updated.cloud.provider = $("#cfg-cloud-provider").value;
  updated.cloud.model = $("#cfg-cloud-model").value.trim();
  updated.cloud.api_key_env = $("#cfg-cloud-key-env").value.trim() || "OPENAI_API_KEY";
  updated.cloud.base_url = $("#cfg-cloud-base-url").value.trim() || null;
  updated.cloud.input_cost_per_1m = Number($("#cfg-cloud-in-cost").value);
  updated.cloud.output_cost_per_1m = Number($("#cfg-cloud-out-cost").value);

  updated.local.provider = $("#cfg-local-provider").value;
  updated.local.runtime = $("#cfg-local-runtime").value;
  updated.local.model = $("#cfg-local-model").value.trim();
  updated.local.base_url = $("#cfg-local-base-url").value.trim();
  updated.local.gpu_hour_cost = Number($("#cfg-local-gpu-cost").value);

  try {
    const res = await fetch("/api/config", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(updated),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(JSON.stringify(data.detail || "Invalid config"));
    state.config = data;
    updateSidebarStatus();
    toast("Saved COLMo configuration");
  } catch (err) {
    toast(`Save failed: ${err.message}`);
  }
});

function renderGatewaySnippet() {
  const origin = window.location.origin;
  $("#gateway-snippet").textContent = `# Python OpenAI SDK pointing directly at your COLMo orchestration harness
from openai import OpenAI

client = OpenAI(base_url="${origin}/v1", api_key="colmo-local")

resp = client.chat.completions.create(
    model="colmo/adaptive",  # colmo/adaptive | colmo/static | colmo/local | colmo/cloud
    messages=[
        {"role": "system", "content": open("quarterly_report.md").read()},
        {"role": "user", "content": "Summarize key risks and cite exact figures."},
    ],
)
print(resp.choices[0].message.content)`;
}

// Init
loadConfigAndHealth();
loadSamples();
