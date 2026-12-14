/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * SPDX-License-Identifier: MIT
 *
 * Single-page UI for the Quark mixed-precision search. No external dependencies.
 * All server-provided strings are inserted with textContent (see h()).
 */
"use strict";

// ---------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------

const $ = (sel, root = document) => root.querySelector(sel);
const SVG_NS = "http://www.w3.org/2000/svg";

/** Create an element. attrs: class, style, on<event>, dataset, or plain attributes. Children: nodes or text. */
function h(tag, attrs = {}, ...children) {
  const el = tag.startsWith("svg:") ? document.createElementNS(SVG_NS, tag.slice(4)) : document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key.startsWith("on") && typeof value === "function") el.addEventListener(key.slice(2), value);
    else if (key === "dataset") Object.assign(el.dataset, value);
    else if (key === "value" && "value" in el) el.value = value;
    else if (key === "checked" || key === "disabled" || key === "selected" || key === "hidden") el[key] = !!value;
    else el.setAttribute(key, value === true ? "" : String(value));
  }
  appendChildren(el, children);
  return el;
}

function appendChildren(el, children) {
  for (const child of children.flat(Infinity)) {
    if (child === undefined || child === null || child === false) continue;
    el.appendChild(child instanceof Node ? child : document.createTextNode(String(child)));
  }
}

function clear(el) {
  while (el.firstChild) el.removeChild(el.firstChild);
  return el;
}

async function api(path, options = {}) {
  const init = { headers: {}, ...options };
  if (options.json !== undefined) {
    init.method = init.method || "POST";
    init.headers["content-type"] = "application/json";
    init.body = JSON.stringify(options.json);
  }
  const response = await fetch(path, init);
  const text = await response.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!response.ok) {
    const err = new Error(typeof data?.detail === "string" ? data.detail : data?.detail?.message || response.statusText);
    err.status = response.status;
    err.data = data;
    throw err;
  }
  return data;
}

function debounce(fn, ms) {
  let timer = null;
  return (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), ms); };
}

const fmtGiB = (bytes) => `${(bytes / 1024 ** 3).toFixed(0)} GiB`;
const fmtMetric = (v) => (v === null || v === undefined || Number.isNaN(v) ? "–" : Number(v).toFixed(4));
const basename = (p) => (p || "").replace(/\/+$/, "").split("/").pop();

function fmtDuration(seconds) {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds)) return "–";
  const s = Math.max(0, Math.round(seconds));
  const hh = Math.floor(s / 3600), mm = Math.floor((s % 3600) / 60), ss = s % 60;
  return hh ? `${hh}h ${String(mm).padStart(2, "0")}m` : `${mm}m ${String(ss).padStart(2, "0")}s`;
}

function fmtPct(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return "–";
  const sign = v > 0 ? "+" : v < 0 ? "−" : "";
  return `${sign}${Math.abs(v * 100).toFixed(2)}%`;
}

function phaseClass(phase) {
  if (phase === "done") return "done";
  if (["failed", "perf_failed", "base_unhealthy"].includes(phase)) return "failed";
  if (["cancelled", "stopped", "not started"].includes(phase)) return "cancelled";
  return "running";
}

function badge(phase) {
  const icon = { done: "✓", failed: "✕", perf_failed: "✕", base_unhealthy: "✕", cancelled: "■", stopped: "⏸" }[phase] || "";
  return h("span", { class: `badge ${phaseClass(phase)}` }, h("span", { class: "dot" }), icon ? `${icon} ` : "", phase || "unknown");
}

// Mode identity colors: categorical slots in a fixed order; native stays neutral (it means "not quantized").
const MODE_ORDER = ["fp8", "ptpc_fp8", "mxfp4", "mxfp4_fp8", "mxfp6_e2m3"];
function modeColor(mode) {
  if (!mode || mode === "native") return "var(--neutral-mark)";
  const idx = MODE_ORDER.indexOf(mode);
  return idx >= 0 ? `var(--series-${idx + 1})` : "var(--text-muted)";
}
const chip = (mode) => h("span", { class: "chip" }, h("span", { class: "sw", style: `background:${modeColor(mode)}` }), mode || "–");

const PARTITION_ORDER = ["linear_attn", "self_attn", "dense_mlp", "routed_moe", "shared_expert", "kv_cache", "attention"];
function partitionsOf(results) {
  const seen = new Set();
  for (const r of results) for (const key of Object.keys(r.config || {})) seen.add(key.replace(/_mode$/, ""));
  const ordered = PARTITION_ORDER.filter((p) => seen.has(p));
  return ordered.concat([...seen].filter((p) => !ordered.includes(p)).sort());
}

const tooltip = $("#tooltip");
function showTooltip(anchor, ...content) {
  clear(tooltip);
  appendChildren(tooltip, content);
  tooltip.hidden = false;
  const rect = anchor.getBoundingClientRect();
  const tw = tooltip.offsetWidth, th = tooltip.offsetHeight;
  let left = rect.left + rect.width / 2 - tw / 2;
  let top = rect.top - th - 8;
  if (top < 4) top = rect.bottom + 8;
  left = Math.min(Math.max(4, left), window.innerWidth - tw - 4);
  tooltip.style.left = `${left}px`;
  tooltip.style.top = `${top}px`;
}
const hideTooltip = () => { tooltip.hidden = true; };

// ---------------------------------------------------------------------------------------------
// Global state & routing
// ---------------------------------------------------------------------------------------------

const app = $("#app");
const state = { schema: null, env: null, cleanup: [] };

async function loadSchema() {
  while (!state.schema) {
    try {
      state.schema = await api("/api/schema");
    } catch (err) {
      if (err.status !== 503) throw err;
      clear(app).appendChild(h("div", { class: "banner note" }, h("span", { class: "icon" }, "…"), err.message));
      await new Promise((resolve) => setTimeout(resolve, 2000));
    }
  }
  return state.schema;
}
async function loadEnv() {
  state.env = await api("/api/env");
  const v = state.env.versions || {};
  $("#versions").textContent = ["amd-quark", "vllm", "torch", "claude-agent-sdk"].map((k) => `${k} ${v[k] || "?"}`).join(" · ");
  $("#mode-badge").hidden = !state.env.mock;
  return state.env;
}

function runCleanup() {
  for (const fn of state.cleanup.splice(0)) { try { fn(); } catch { /* ignore */ } }
  hideTooltip();
}

async function route() {
  runCleanup();
  if (!state.env) loadEnv().catch(() => {});
  const hash = location.hash || "#/new";
  const [path, query] = hash.slice(1).split("?");
  const params = new URLSearchParams(query || "");
  const parts = path.split("/").filter(Boolean);
  document.querySelectorAll("header nav a").forEach((a) => a.classList.toggle("active", a.dataset.nav === parts[0]));
  clear(app);
  try {
    if (parts[0] === "runs") await viewRuns();
    else if (parts[0] === "run" && parts[1]) await viewRun(decodeURIComponent(parts[1]));
    else await viewNew(params.get("clone"), params.get("suggestion"));
  } catch (err) {
    clear(app).appendChild(h("div", { class: "banner error" }, h("span", { class: "icon" }, "✕"), `Error: ${err.message}`));
  }
}
window.addEventListener("hashchange", route);

// ---------------------------------------------------------------------------------------------
// New run: form
// ---------------------------------------------------------------------------------------------

function defaultForm(schema, env) {
  const args = {};
  for (const f of schema.fields) args[f.dest] = f.default;
  if (env.detected_hardware) args.gpu_type = env.detected_hardware;
  const free = [...(env.gpus || [])];
  free.sort((a, b) => (a.utilization || 0) - (b.utilization || 0) || b.free_bytes - a.free_bytes);
  const gpus = free.length ? [free[0].index] : [];
  const runtime = { gpus, tensor_parallel: gpus.length || 1 };
  for (const rf of schema.runtime) if (rf.default !== undefined) runtime[rf.dest] = rf.default;
  const agent = {};
  for (const af of schema.agent) agent[af.dest] = af.default;
  return { args, runtime, agent };
}

async function viewNew(cloneId, suggestionIndex) {
  const [schema, env] = await Promise.all([loadSchema(), loadEnv()]);
  let form = defaultForm(schema, env);
  let cloneNote = null;
  const suggested = new Set();
  if (cloneId) {
    const run = await api(`/api/runs/${encodeURIComponent(cloneId)}`);
    const prev = run.request?.form;
    if (prev) {
      form = {
        args: { ...form.args, ...prev.args },
        runtime: { ...form.runtime, ...prev.runtime },
        agent: { ...form.agent, ...(prev.agent || {}) },
      };
      cloneNote = `Pre-filled from run ${cloneId}.`;
    }
    const suggestion = suggestionIndex !== null ? run.summary?.suggestions?.[Number(suggestionIndex)] : null;
    if (suggestion) {
      const argDests = new Set(schema.fields.map((f) => f.dest));
      const runtimeDests = new Set(schema.runtime.map((f) => f.dest));
      for (const [key, value] of Object.entries(suggestion.changes || {})) {
        if (argDests.has(key)) form.args[key] = value;
        else if (runtimeDests.has(key)) form.runtime[key] = value;
        else form.agent[key] = value;
        suggested.add(key);
      }
      cloneNote = `Pre-filled from run ${cloneId} with the agent's suggestion: ${suggestion.rationale}`;
    }
  }

  const fieldEls = {};      // dest -> wrapper element (for errors / visibility)
  const fieldsByDest = Object.fromEntries(schema.fields.map((f) => [f.dest, f]));
  const commandPre = h("pre", { class: "command" }, "…");
  const checksList = h("ul", { class: "checks" });
  const startBtn = h("button", { class: "primary", disabled: true, onclick: start }, "Start agent run");
  const startMsg = h("div", { class: "muted", style: "font-size:12px;margin-top:6px" });
  let previewOk = false;
  let blockers = 1;

  // --- field widgets --------------------------------------------------------------------------

  function setArg(dest, value) { form.args[dest] = value; onChange(); }
  function setRuntime(dest, value) { form.runtime[dest] = value; onChange(); }

  function fieldWrap(f, control, { wide = false } = {}) {
    const wrap = h("div", { class: `field${wide ? " wide" : ""}${suggested.has(f.dest) ? " suggested" : ""}` });
    const label = f.kind === "bool" ? null : h("label", { for: `f-${f.dest}` }, f.label || f.dest, f.required ? " *" : "");
    appendChildren(wrap, [label, control]);
    if (f.note) wrap.appendChild(h("div", { class: "note" }, f.note));
    if (f.help) wrap.appendChild(h("div", { class: "help" }, f.flags ? `${f.flags[0]} — ${f.help}` : f.help));
    wrap.appendChild(h("div", { class: "err" }));
    fieldEls[f.dest] = wrap;
    return wrap;
  }

  function numberInput(f, value, onInput) {
    return h("input", {
      type: "number", id: `f-${f.dest}`, value: value ?? "", min: f.min, max: f.max,
      step: f.step ?? (f.kind === "int" ? 1 : "any"), placeholder: f.placeholder,
      oninput: (e) => onInput(e.target.value === "" ? null : Number(e.target.value)),
    });
  }

  // Layer precision modes (per GPU type) and KV cache modes. No layer mode selected = quark-quant-perf's defaults.
  let modesBox = null;
  function renderModes() {
    const gpuType = form.args.gpu_type;
    const supported = schema.layer_modes[gpuType] || [];
    const selected = new Set(form.args.layer_precision_candidates || []);
    clear(modesBox);
    for (const mode of supported) {
      modesBox.appendChild(h("label", {},
        h("input", {
          type: "checkbox", checked: selected.has(mode),
          onchange: (e) => {
            if (e.target.checked) selected.add(mode); else selected.delete(mode);
            const list = supported.filter((m) => selected.has(m));
            form.args.layer_precision_candidates = list.length ? list : null;
            onChange();
          },
        }),
        chip(mode)));
    }
    const defaults = (schema.default_layer_modes[gpuType] || []).join(", ");
    modesBox.appendChild(h("div", { class: "note", style: "width:100%" }, selected.size
      ? "native is always kept as the fallback."
      : `None selected: quark-quant-perf searches its defaults for ${gpuType} (${defaults}).`));
  }

  // native is always searched: quark-quant-perf cannot express an fp8-only KV cache search.
  function kvModes(f) {
    const box = h("div", { class: "choices" });
    const selected = new Set(form.args.kv_cache_precision_candidates || schema.kv_cache_modes);
    selected.add("native");
    for (const mode of schema.kv_cache_modes) {
      box.appendChild(h("label", {}, h("input", {
        type: "checkbox", checked: selected.has(mode), disabled: mode === "native",
        onchange: (e) => {
          if (e.target.checked) selected.add(mode); else selected.delete(mode);
          const list = schema.kv_cache_modes.filter((m) => selected.has(m));
          form.args.kv_cache_precision_candidates = list.length === schema.kv_cache_modes.length ? null : list;
          onChange();
        },
      }), chip(mode)));
    }
    return fieldWrap(f, box);
  }

  function renderField(f) {
    const value = form.args[f.dest];
    if (f.kind === "bool") {
      const control = h("label", { class: "check" },
        h("input", { type: "checkbox", id: `f-${f.dest}`, checked: !!value, onchange: (e) => setArg(f.dest, e.target.checked) }),
        f.label || f.dest);
      return fieldWrap(f, control);
    }
    if (f.widget === "layer_modes") {
      modesBox = h("div", { class: "choices" });
      renderModes();
      return fieldWrap(f, modesBox, { wide: true });
    }
    if (f.widget === "kv_modes") return kvModes(f);
    if (f.widget === "radio") {
      const box = h("div", { class: "choices" });
      for (const c of f.choices) {
        box.appendChild(h("label", {}, h("input", {
          type: "radio", name: `f-${f.dest}`, value: c, checked: value === c,
          onchange: () => { setArg(f.dest, c); updateVisibility(); },
        }), c));
      }
      return fieldWrap(f, box);
    }
    if (f.choices) {
      const select = h("select", {
        id: `f-${f.dest}`,
        onchange: (e) => {
          form.args[f.dest] = e.target.value === "" ? null : e.target.value;
          if (f.dest === "gpu_type") { form.args.layer_precision_candidates = null; renderModes(); }
          onChange();
        },
      }, [
        f.default === null || f.default === undefined
          ? h("option", { value: "", selected: value === null || value === undefined }, f.placeholder ? `(default: ${f.placeholder})` : "(default)")
          : null,
        ...f.choices.map((c) => h("option", {
          value: c, selected: value === c, disabled: f.enabled_choices && !f.enabled_choices.includes(c),
        }, c)),
      ]);
      return fieldWrap(f, select);
    }
    if (f.widget === "lines") {  // repeatable option: one value per line, values may contain spaces
      const ta = h("textarea", {
        id: `f-${f.dest}`, rows: 2, placeholder: `${f.placeholder || ""}  (one per line)`,
        value: (value || []).join("\n"),
        oninput: (e) => {
          const items = e.target.value.split("\n").map((s) => s.trim()).filter(Boolean);
          setArg(f.dest, items.length ? items : null);
        },
      });
      return fieldWrap(f, ta, { wide: true });
    }
    if (f.widget === "list") {
      const ta = h("textarea", {
        id: `f-${f.dest}`, rows: 2, placeholder: `${f.placeholder || ""}  (one per line)`,
        value: (value || []).join("\n"),
        oninput: (e) => {
          const items = e.target.value.split(/\s+/).map((s) => s.trim()).filter(Boolean);
          setArg(f.dest, items.length ? items : null);
        },
      });
      return fieldWrap(f, ta, { wide: true });
    }
    if (f.widget === "path") {
      const input = h("input", {
        type: "text", id: `f-${f.dest}`, value: value || "", placeholder: f.placeholder,
        oninput: (e) => setArg(f.dest, e.target.value.trim() || null),
      });
      const browse = h("button", {
        type: "button",
        onclick: () => openBrowser(input.value, (path) => { input.value = path; setArg(f.dest, path); }),
      }, "Browse…");
      return fieldWrap(f, h("div", { class: "inline" }, input, browse), { wide: f.dest === "model_dir" });
    }
    if (f.kind === "int" || f.kind === "float") {
      const wrap = fieldWrap(f, numberInput(f, value, (v) => { setArg(f.dest, v); if (f.dest === "accuracy_gap") explainThreshold(); }));
      if (f.dest === "accuracy_gap") wrap.insertBefore(h("div", { class: "note", id: "threshold-explain" }), wrap.querySelector(".help"));
      return wrap;
    }
    return fieldWrap(f, h("input", {
      type: "text", id: `f-${f.dest}`, value: value ?? "", placeholder: f.placeholder,
      oninput: (e) => setArg(f.dest, e.target.value.trim() || null),
    }));
  }

  function explainThreshold() {
    const el = $("#threshold-explain");
    if (!el) return;
    const gap = Number(form.args.accuracy_gap ?? 0.02);
    el.textContent = Number.isFinite(gap)
      ? `Exported model must score ≥ baseline × ${(1 - gap).toFixed(3)} (≤ ${(gap * 100).toFixed(1)}% relative loss).`
      : "";
  }

  function updateVisibility() {
    for (const f of schema.fields) {
      if (!f.show_if || !fieldEls[f.dest]) continue;
      const visible = Object.entries(f.show_if).every(([k, v]) => form.args[k] === v);
      fieldEls[f.dest].hidden = !visible;
    }
    explainThreshold();
  }

  // --- runtime group --------------------------------------------------------------------------

  const gpuBox = h("div", { class: "gpus" });
  const tpInput = h("input", {
    type: "number", min: 1, value: form.runtime.tensor_parallel,
    oninput: (e) => setRuntime("tensor_parallel", e.target.value === "" ? null : Number(e.target.value)),
  });

  function renderGpus() {
    clear(gpuBox);
    const busy = new Set(state.env.busy_gpus || []);
    if (state.env.gpu_error) gpuBox.appendChild(h("div", { class: "muted" }, state.env.gpu_error));
    for (const g of state.env.gpus || []) {
      const selected = form.runtime.gpus.includes(g.index);
      const usedFrac = g.used_bytes / g.total_bytes;
      const card = h("div", {
        class: `gpu${selected ? " selected" : ""}${busy.has(g.index) ? " busy" : ""}`,
        role: "checkbox", tabindex: 0, "aria-checked": String(selected),
        title: busy.has(g.index) ? "Used by an active UI run" : "",
        onclick: toggle, onkeydown: (e) => { if (e.key === " " || e.key === "Enter") { e.preventDefault(); toggle(); } },
      },
      h("div", { class: "top" }, h("span", {}, `GPU ${g.index}`), h("span", { class: "muted" }, g.gfx)),
      h("div", { class: "meter", "aria-hidden": "true" }, h("div", { style: `width:${(usedFrac * 100).toFixed(1)}%` })),
      h("div", { class: "meta" }, `${fmtGiB(g.free_bytes)} free / ${fmtGiB(g.total_bytes)}`,
        g.utilization !== null ? ` · ${g.utilization}% busy` : ""));
      function toggle() {
        const set = new Set(form.runtime.gpus);
        if (set.has(g.index)) set.delete(g.index); else set.add(g.index);
        form.runtime.gpus = [...set].sort((a, b) => a - b);
        form.runtime.tensor_parallel = form.runtime.gpus.length || 1;
        tpInput.value = form.runtime.tensor_parallel;
        renderGpus();
        onChange();
      }
      gpuBox.appendChild(card);
    }
  }

  function runtimeField(rf) {
    const f = { ...rf, flags: null };
    if (rf.kind === "gpus") {
      const refresh = h("button", { type: "button", class: "small", onclick: async () => { await loadEnv(); renderGpus(); onChange(); } }, "Refresh");
      const wrap = fieldWrap(f, h("div", {}, gpuBox, h("div", { style: "margin-top:6px" }, refresh)), { wide: true });
      renderGpus();
      return wrap;
    }
    if (rf.dest === "tensor_parallel") return fieldWrap(f, tpInput);
    if (rf.dest === "gpu_memory_utilization") {
      const num = h("input", { type: "number", min: rf.min, max: rf.max, step: 0.01, value: form.runtime[rf.dest], style: "width:90px" });
      const range = h("input", { type: "range", min: rf.min, max: rf.max, step: rf.step, value: form.runtime[rf.dest] });
      range.addEventListener("input", () => { num.value = range.value; setRuntime(rf.dest, Number(range.value)); });
      num.addEventListener("input", () => { range.value = num.value; setRuntime(rf.dest, num.value === "" ? null : Number(num.value)); });
      return fieldWrap(f, h("div", { class: "inline" }, range, num));
    }
    if (rf.choices) {
      return fieldWrap(f, h("select", { onchange: (e) => setRuntime(rf.dest, e.target.value) },
        rf.choices.map((c) => h("option", { value: c, selected: form.runtime[rf.dest] === c }, c))));
    }
    return fieldWrap(f, h("input", {
      type: "text", class: "mono", value: form.runtime[rf.dest] || "", placeholder: "--max-model-len 8192",
      oninput: (e) => setRuntime(rf.dest, e.target.value),
    }), { wide: true });
  }

  function agentField(af) {
    const f = { ...af, flags: null };
    const set = (value) => { form.agent[af.dest] = value; onChange(); };
    if (af.choices) {
      const select = h("select", { id: `f-${af.dest}`, onchange: (e) => { set(e.target.value); describe(); } },
        af.choices.map((c) => h("option", { value: c, selected: form.agent[af.dest] === c }, c)));
      const desc = h("div", { class: "note" });
      const describe = () => { desc.textContent = af.descriptions?.[form.agent[af.dest]] || ""; };
      describe();
      return fieldWrap(f, h("div", {}, select, desc));
    }
    if (af.kind === "text") {
      return fieldWrap(f, h("textarea", {
        id: `f-${af.dest}`, rows: 3, value: form.agent[af.dest] || "", placeholder: "e.g. Prefer keeping attention layers native.",
        oninput: (e) => set(e.target.value),
      }), { wide: true });
    }
    return fieldWrap(f, numberInput(f, form.agent[af.dest], set));
  }

  // --- layout ---------------------------------------------------------------------------------

  const formCol = h("div");
  if (cloneNote) formCol.appendChild(h("div", { class: "banner note" }, h("span", { class: "icon" }, "i"), cloneNote));
  for (const group of schema.groups) {
    const fields = h("div", { class: "fields" });
    if (group.id === "runtime") schema.runtime.forEach((rf) => fields.appendChild(runtimeField(rf)));
    else if (group.id === "agent") schema.agent.forEach((af) => fields.appendChild(agentField(af)));
    else schema.fields.filter((f) => f.group === group.id).forEach((f) => fields.appendChild(renderField(f)));
    if (!fields.childNodes.length) continue;
    formCol.appendChild(group.advanced
      ? h("details", { class: "card advanced" }, h("summary", {}, h("h3", { style: "display:inline" }, `${group.title} (advanced)`)), fields)
      : h("section", { class: `card${group.id === "support" ? " support-card" : ""}` }, h("h3", {}, group.title), fields));
  }
  // The prompt preview box is editable; once edited, form changes no longer overwrite it.
  const PROMPT_HEADER = "# System appendix\n\n";
  const PROMPT_SEPARATOR = "\n\n---\n\n";
  const promptState = { edited: false };
  const promptBox = h("textarea", {
    class: "command prompt", spellcheck: false, rows: 30,
    oninput: () => { promptState.edited = true; },
  }, "Loading…");
  const commandPane = h("div", {},
    h("div", { class: "muted small-label" }, "Equivalent quark-quant-perf command (the agent builds its own from the prompt; the policy auto-approves a launch that matches the session, GPUs and model)"),
    commandPre);
  const promptPane = h("div", { hidden: true }, promptBox);
  let activeTab = "command";
  const tabButtons = ["command", "prompt"].map((tab) => h("button", {
    type: "button", class: `tab${tab === activeTab ? " active" : ""}`,
    onclick: () => {
      activeTab = tab;
      tabButtons.forEach((b) => b.classList.toggle("active", b.textContent.toLowerCase() === tab));
      commandPane.hidden = tab !== "command";
      promptPane.hidden = tab !== "prompt";
      if (tab === "prompt") runPromptPreview();
    },
  }, tab === "command" ? "Command" : "Prompt"));
  const copyBtn = h("button", { type: "button", class: "small", onclick: () => navigator.clipboard?.writeText(activeTab === "command" ? commandPre.textContent : promptBox.value) }, "Copy");
  const healthLine = h("div", { class: "health muted" }, "Checking agent…");
  const side = h("div", { class: "side" },
    h("section", { class: "card" },
      h("div", { class: "inline", style: "justify-content:space-between;margin-bottom:8px" }, h("div", { class: "tabs" }, tabButtons), copyBtn),
      commandPane, promptPane),
    h("section", { class: "card" }, h("h3", {}, "Pre-flight checks"), checksList, h("div", { style: "margin-top:12px" }, startBtn, startMsg), healthLine),
  );
  api("/api/agent/health").then((health) => {
    clear(healthLine);
    if (health.ok) {
      appendChildren(healthLine, [h("span", { class: "pass" }, "✓ "), `Agent ready · claude ${health.cli_version} · SDK ${health.sdk_version} · ${health.auth?.authMethod || "authenticated"}`]);
    } else {
      appendChildren(healthLine, [h("span", { class: "fail" }, "✕ "), `Agent unavailable: ${health.error}`]);
    }
  }).catch((err) => { healthLine.textContent = `Agent health check failed: ${err.message}`; });
  app.appendChild(h("div", { class: "layout-new" }, formCol, side));
  updateVisibility();

  // --- validation -----------------------------------------------------------------------------

  const runPreflight = debounce(async () => {
    try {
      const { checks } = await api("/api/preflight", { json: form });
      renderChecks(checks);
    } catch (err) {
      renderChecks([{ level: "blocker", message: `Pre-flight failed: ${err.message}` }]);
    }
  }, 600);

  function renderChecks(checks) {
    clear(checksList);
    blockers = checks.filter((c) => c.level === "blocker").length;
    const icons = { blocker: "✕", warning: "!", info: "i" };
    for (const c of checks) {
      checksList.appendChild(h("li", { class: c.level },
        h("span", { class: "icon", "aria-label": c.level }, icons[c.level] || "•"),
        h("div", {}, h("div", {}, c.message), c.suggestion ? h("div", { class: "suggestion" }, c.suggestion) : null)));
    }
    if (!checks.length) checksList.appendChild(h("li", { class: "info" }, h("span", { class: "icon" }, "✓"), "All checks passed."));
    updateStart();
  }

  function updateStart() {
    startBtn.disabled = !previewOk || blockers > 0;
    startMsg.textContent = !previewOk ? "Fix the highlighted fields." : blockers ? "Resolve the blockers above to start." : "Start opens an agent session; it runs the pre-flight again and launches the search.";
  }

  const runPreview = debounce(async () => {
    let result;
    try { result = await api("/api/preview", { json: form }); } catch (err) { result = { ok: false, errors: { form: err.message } }; }
    for (const [dest, wrap] of Object.entries(fieldEls)) {
      const msg = result.ok ? "" : result.errors?.[dest] || "";
      wrap.classList.toggle("has-error", !!msg);
      wrap.querySelector(":scope > .err").textContent = msg;
    }
    previewOk = !!result.ok;
    commandPre.textContent = result.ok ? result.command : Object.entries(result.errors || {}).map(([k, v]) => `${k}: ${v}`).join("\n");
    updateStart();
    runPreflight();
    if (activeTab === "prompt") runPromptPreview();
  }, 200);

  const runPromptPreview = debounce(async () => {
    if (promptState.edited) return;  // keep what the user typed
    try {
      const result = await api("/api/prompt-preview", { json: form });
      promptBox.value = result.ok
        ? (result.system_append ? `${PROMPT_HEADER}${result.system_append}${PROMPT_SEPARATOR}${result.task_prompt}` : result.task_prompt)
        : Object.entries(result.errors || {}).map(([k, v]) => `${k}: ${v}`).join("\n");
    } catch (err) {
      promptBox.value = `Prompt preview failed: ${err.message}`;
    }
  }, 700);

  /** Split the edited preview back into the system appendix and the task prompt. */
  function editedPrompt() {
    const text = promptBox.value.startsWith(PROMPT_HEADER) ? promptBox.value.slice(PROMPT_HEADER.length) : promptBox.value;
    const cut = text.indexOf(PROMPT_SEPARATOR);
    return cut < 0
      ? { system_append: "", task_prompt: text }
      : { system_append: text.slice(0, cut), task_prompt: text.slice(cut + PROMPT_SEPARATOR.length) };
  }

  function onChange() { previewOk = false; updateStart(); runPreview(); }

  async function start() {
    startBtn.disabled = true;
    startMsg.textContent = "Starting…";
    try {
      const body = promptState.edited
        ? { ...form, prompt_override: editedPrompt() }
        : form;
      const { run_id } = await api("/api/runs", { json: body });
      location.hash = `#/run/${encodeURIComponent(run_id)}`;
    } catch (err) {
      if (err.data?.detail?.checks) renderChecks(err.data.detail.checks);
      startMsg.textContent = `Could not start: ${err.message}`;
      startBtn.disabled = false;
    }
  }

  onChange();
}

// ---------------------------------------------------------------------------------------------
// Directory browser
// ---------------------------------------------------------------------------------------------

const fsDialog = $("#fs-dialog");
let fsCurrent = null;
let fsChoose = null;
$("#fs-cancel").addEventListener("click", () => fsDialog.close());
$("#fs-choose").addEventListener("click", () => { if (fsCurrent && fsChoose) fsChoose(fsCurrent); fsDialog.close(); });

async function fsNavigate(path) {
  const list = clear($("#fs-list"));
  let data;
  try {
    data = await api(`/api/fs${path ? `?path=${encodeURIComponent(path)}` : ""}`);
  } catch (err) {
    if (path) return fsNavigate(null);
    list.appendChild(h("div", { class: "muted" }, err.message));
    return;
  }
  fsCurrent = data.path;
  $("#fs-path").textContent = data.path || "(allowed roots)";
  $("#fs-choose").disabled = !data.path;
  if (data.path) list.appendChild(h("div", { onclick: () => fsNavigate(data.parent) }, data.parent ? ".. (up)" : ".. (roots)"));
  for (const e of data.entries) {
    list.appendChild(h("div", {
      onclick: () => fsNavigate(e.path),
      ondblclick: () => { if (e.is_model && fsChoose) { fsChoose(e.path); fsDialog.close(); } },
      title: e.is_model ? "Double-click to select this model" : "",
    }, h("span", {}, `${e.name}/`), e.is_model ? h("span", { class: "model" }, "✓ model") : null));
  }
  if (!data.entries.length) list.appendChild(h("div", { class: "muted" }, "(no subdirectories)"));
}

function openBrowser(initial, onChoose) {
  fsChoose = onChoose;
  fsDialog.showModal();
  // Open the parent so sibling models are visible; falls back to the roots if it is not allowed.
  const parent = initial ? initial.replace(/\/+$/, "").replace(/\/[^/]*$/, "") : "";
  fsNavigate(parent || null);
}

// ---------------------------------------------------------------------------------------------
// Runs list
// ---------------------------------------------------------------------------------------------

async function viewRuns() {
  const body = h("tbody");
  const table = h("table", {},
    h("thead", {}, h("tr", {}, ["Run", "Model", "GPU type", "GPUs", "Stage", "Agent", "Verdict", "Accuracy gap", "Gain", "Search", "Cost", "Started", ""].map((t) => h("th", {}, t)))),
    body);
  app.appendChild(h("section", { class: "card" }, h("h2", {}, "Runs"), h("div", { class: "table-wrap" }, table)));

  async function refresh() {
    const { runs } = await api("/api/runs");
    clear(body);
    if (!runs.length) body.appendChild(h("tr", {}, h("td", { colspan: 13, class: "muted" }, "No runs yet. ", h("a", { href: "#/new" }, "Start one."))));
    for (const r of runs) {
      const st = r.status || {};
      const created = r.created_at ? new Date(r.created_at) : null;
      const open = () => { location.hash = `#/run/${encodeURIComponent(r.id)}`; };
      const ag = r.agent || {};
      body.appendChild(h("tr", { class: "clickable", onclick: open },
        h("td", { class: "mono runid", title: r.id }, r.id.replace(/-[0-9a-f]{4}$/, ""), r.mock ? h("span", { class: "badge mock", style: "margin-left:6px" }, "MOCK") : null),
        h("td", { title: r.model_dir || "" }, basename(r.model_dir)),
        h("td", {}, r.gpu_type || "–"),
        h("td", {}, (r.gpus || []).join(",")),
        h("td", {}, badge(st.stopped ? "stopped" : st.phase === "not_started" ? "not started" : st.phase)),
        h("td", {}, agentBadge(ag), ag.model ? h("div", { class: "muted", style: "font-size:11px" }, ag.model) : null),
        h("td", {}, r.verdict ? r.verdict.replace("_", " ") : "–"),
        h("td", { class: "num" }, r.accuracy_gap != null ? `${(r.accuracy_gap * 100).toFixed(2)}%` : "–"),
        h("td", { class: "num" }, r.final_gain != null ? `${Number(r.final_gain).toFixed(2)}x` : "–"),
        h("td", { class: "num" }, r.total ? `${r.evaluated ?? 0}/${r.total}` : "–"),
        h("td", { class: "num" }, (ag.live_cost_usd ?? ag.total_cost_usd) != null ? `${ag.cost_is_estimate ? "≈ " : ""}$${Number(ag.live_cost_usd ?? ag.total_cost_usd).toFixed(3)}` : "–"),
        h("td", {}, created ? created.toLocaleString() : "–"),
        h("td", {},
          h("button", { class: "small", onclick: (e) => { e.stopPropagation(); location.hash = `#/new?clone=${encodeURIComponent(r.id)}`; } }, "Clone"), " ",
          !["starting", "running"].includes(ag.state) && !st.alive
            ? h("button", { class: "small danger", onclick: async (e) => {
              e.stopPropagation();
              if (!confirm(`Delete run ${r.id}? This permanently removes its run directory, including the logs, the results and the exported model checkpoint (session/quant_ckpt).`)) return;
              await api(`/api/runs/${encodeURIComponent(r.id)}`, { method: "DELETE" });
              refresh();
            } }, "Delete")
            : null)));
    }
  }
  await refresh();
  const timer = setInterval(refresh, 5000);
  state.cleanup.push(() => clearInterval(timer));
}

// ---------------------------------------------------------------------------------------------
// Run detail
// ---------------------------------------------------------------------------------------------

// quark-quant-perf stages (progress.json / state.json "stage"), in pipeline order.
const PHASES = [
  ["baseline_health", "Baseline health"], ["quantize", "Quantize / search"], ["land", "Load quantized model"],
  ["accuracy", "Accuracy gate"], ["perfopt", "Throughput / PerfOpt"], ["final", "FINAL reports"], ["done", "Done"],
];

async function viewRun(runId) {
  const run = await api(`/api/runs/${encodeURIComponent(runId)}`);
  const request = run.request || {};
  const args = request.form?.args || {};
  const gapThreshold = Number(args.accuracy_gap ?? 0.02);
  let status = run.status || {};
  let results = run.results;
  let finalReport = run.final;
  let renderedFinal = null;
  let finalRequest = 0;
  let agentState = run.agent || {};
  let summary = run.summary;
  const mockScenario = request.agent?.scenario;
  const logLines = [];
  const MAX_LOG_LINES = 5000;
  const health = await api("/api/agent/health").catch(() => ({ models: [] }));

  const titleBadge = h("span", { class: "inline" });
  const cancelBtn = h("button", { class: "danger", onclick: cancel }, "Cancel run");
  const interruptBtn = h("button", { onclick: interrupt }, "Interrupt agent");
  const reattachBtn = h("button", { onclick: reattach }, "Reattach agent");
  const agent = agentPanel(runId, health, () => agentState);
  const summaryBox = h("div");
  const finalBox = h("div");
  const banners = h("div");
  const openNotices = new Set();
  const phases = h("div", { class: "phases" });
  const currentProgress = h("section", { class: "card current-progress", role: "status", "aria-live": "polite" });
  const tiles = h("div", { class: "tiles" });
  const tableBox = h("div", { class: "table-wrap" });
  const chartRank = h("div");
  const chartRoof = h("div");
  const logPre = h("pre", { class: "log", "aria-live": "off" });
  const logFilter = h("select", { onchange: renderLog },
    h("option", { value: "all" }, "All output"), h("option", { value: "quark" }, "Quark lines"), h("option", { value: "warn" }, "Warnings & errors"));
  const autoScroll = h("input", { type: "checkbox", checked: true });

  app.appendChild(h("div", { class: "inline", style: "justify-content:space-between;margin-bottom:12px;flex-wrap:wrap" },
    h("div", { class: "inline" }, h("h2", { style: "margin:0" }, basename(args.model_dir)), titleBadge, h("span", { class: "muted mono" }, runId)),
    h("div", { class: "inline" },
      cancelBtn, interruptBtn, reattachBtn,
      h("button", { onclick: () => { location.hash = `#/new?clone=${encodeURIComponent(runId)}`; } }, "Clone"),
      h("details", { class: "artifacts" }, h("summary", {}, "Artifacts"),
        h("div", { class: "artifact-list" }, ...[...(request.prompt_edited ? ["prompt.generated.md"] : []), "prompt.md", "transcript.jsonl",
          "final.md", "final.json", "session_report.md", "session_breakdown.json", "progress.json", "state.json", "quant_perf.log",
          "summary.json", "agent.json", "command.sh"].map((name) =>
          h("a", { href: `/api/runs/${encodeURIComponent(runId)}/artifacts/${name}`, download: "" }, name)))))));
  app.appendChild(banners);
  app.appendChild(phases);
  app.appendChild(currentProgress);
  app.appendChild(tiles);
  app.appendChild(agent.element);
  app.appendChild(summaryBox);
  app.appendChild(finalBox);
  app.appendChild(h("section", { class: "card" }, h("h3", {}, "Mixed-precision search candidates (screening accuracy)"), tableBox));
  const roofCard = h("section", { class: "card", hidden: true }, h("h3", {}, "Accuracy vs. Roofline decode score"), chartRoof);
  app.appendChild(h("div", { class: "charts" },
    h("section", { class: "card" }, h("h3", {}, "Screening accuracy by candidate"), chartRank), roofCard));
  app.appendChild(h("section", { class: "card" },
    h("div", { class: "inline", style: "justify-content:space-between;margin-bottom:8px" },
      h("h3", { style: "margin:0" }, "quark-quant-perf output (session/quant_perf.log)"),
      h("div", { class: "inline" }, logFilter, h("label", { class: "check", style: "font-weight:400" }, autoScroll, "Follow"))),
    logPre));
  app.appendChild(h("section", { class: "card" }, h("h3", {}, "Equivalent quark-quant-perf command"),
    h("pre", { class: "command" }, request.launch_command || "–")));

  // --- renderers ------------------------------------------------------------------------------

  const metricName = () => results?.metric || "gsm8k";
  const higherBetter = () => true;
  const baselineValue = () => results?.baseline_metrics?.[metricName()] ?? status.baseline?.[metricName()] ?? null;
  const passLine = () => {
    const b = baselineValue();
    return typeof b === "number" ? b * (1 - gapThreshold) : null;
  };

  function renderHeader() {
    clear(titleBadge);
    titleBadge.appendChild(h("span", { class: "muted" }, "quant-perf"));
    titleBadge.appendChild(badge(status.stopped ? "stopped" : status.phase === "not_started" ? "not started" : status.display_phase || status.phase));
    titleBadge.appendChild(h("span", { class: "muted" }, "agent"));
    titleBadge.appendChild(agentBadge(agentState));
    if (mockScenario) titleBadge.appendChild(h("span", { class: "badge mock", title: "Scripted mock search, no GPU workload" }, `MOCK · ${mockScenario}`));
    if (request.prompt_edited) {
      titleBadge.appendChild(h("span", {
        class: "badge warn",
        title: "The user edited the prompt before Start (see prompt.generated.md for the original)",
      }, h("span", { class: "dot" }), "edited prompt"));
    }
    const searchActive = Boolean(status.alive);
    const agentActive = ["starting", "running"].includes(agentState.state);
    cancelBtn.hidden = !(searchActive || agentActive);
    interruptBtn.hidden = !(agentState.connected && agentState.turn_running);
    reattachBtn.hidden = agentState.connected || !agentState.session_id || ["starting", "running"].includes(agentState.state);
  }

  function renderSummary() {
    clear(summaryBox);
    if (summary?.verdict || summary?.suggestions?.length) summaryBox.appendChild(summaryCard(runId, summary, results));
  }

  function briefDetail(text) {
    const lines = String(text || "").trim().split(/\r?\n/);
    const first = lines[0];
    const line = first.startsWith("Traceback")
      ? lines.reverse().find((line) => /^(?:[\w.]*Error|[\w.]*Exception):/.test(line)) || first
      : first;
    return line.length > 160 ? `${line.slice(0, 159)}…` : line;
  }

  function currentStageDetail() {
    const phase = status.display_phase || status.phase;
    const detail = status.stage_detail;
    if (phase === "land" && (!detail || detail.startsWith("Quark public mixed-precision search"))) {
      return "Loading the exported quantized model for real accuracy evaluation.";
    }
    return briefDetail(detail);
  }

  function runNotice(key, severity, icon, label, preview, detail) {
    return h("div", { class: `banner ${severity} run-notice` }, h("span", { class: "icon" }, icon),
      h("div", { class: "grow" },
        h("div", { class: "notice-line" }, h("strong", {}, label), preview ? ` · ${briefDetail(preview)}` : null),
        detail ? h("details", { "data-notice": key, open: openNotices.has(key) },
          h("summary", {}, "Details"), h("pre", {}, detail)) : null));
  }

  function renderStatus() {
    renderHeader();

    banners.querySelectorAll("details[data-notice]").forEach((detail) => {
      if (detail.open) openNotices.add(detail.dataset.notice);
      else openNotices.delete(detail.dataset.notice);
    });
    clear(banners);
    if (status.stopped) {
      banners.appendChild(runNotice("stopped", "warn", "⏸", `Paused at ${status.phase} · resumable`, null,
        "quark-quant-perf is not running. The agent can resume this session with the same --session-dir. "
        + "Use Reattach if the agent is detached."));
    }
    if (status.terminal && status.phase !== "done") {
      banners.appendChild(runNotice("terminal", "error", "✕", `Run ended · ${status.phase}`, status.stage_detail, status.stage_detail));
    }
    const warnings = status.warnings || [];
    if (warnings.length) {
      banners.appendChild(runNotice("warnings", "warn", "!", `${warnings.length} warning(s)`, warnings[warnings.length - 1],
        warnings.map((warning, i) => `${i + 1}. ${warning}`).join("\n\n")));
    }
    if (status.quant_ckpt_dir && status.terminal) {
      banners.appendChild(runNotice("checkpoint", "note", "✓", "Quantized checkpoint available", basename(status.quant_ckpt_dir), status.quant_ckpt_dir));
    }

    clear(phases);
    const phase = status.display_phase || status.phase;
    const performance = args.performance_mode || (args.target_gain ? "optimize" : "off");
    const visiblePhases = PHASES.filter(([p]) => p !== "perfopt" || performance !== "off");
    const idx = visiblePhases.findIndex(([p]) => p === phase);
    visiblePhases.forEach(([p, label], i) => {
      const cls = p === phase ? "current" : (idx >= 0 && i < idx ? "done" : "");
      phases.appendChild(h("span", { class: cls, "aria-current": cls === "current" ? "step" : null },
        cls === "current" ? `▶ ${label}` : cls === "done" ? `✓ ${label}` : label));
    });
    if (idx < 0 && status.terminal) phases.appendChild(h("span", { class: "current" }, phase));
    renderProgress();
    renderTiles();
    renderFinal();
  }

  function renderProgress() {
    clear(currentProgress);
    const phase = status.display_phase || status.phase;
    const running = Boolean(status.alive && (!status.terminal || phase === "final"));
    const preparing = status.phase === "not_started" && ["starting", "running"].includes(agentState.state);
    const active = running || preparing;
    currentProgress.classList.toggle("active", active);
    const label = PHASES.find(([p]) => p === phase)?.[1] || (preparing ? "Preparing run" : phase.replaceAll("_", " "));
    const activity = running ? "RUNNING" : preparing ? "AGENT PREPARING" : status.stopped ? "PAUSED · resumable" : status.terminal ? "COMPLETED" : "WAITING";
    currentProgress.appendChild(h("div", { class: "progress-heading" },
      h("span", { class: active ? "activity-spinner" : "progress-symbol", "aria-hidden": "true" }, active ? "" : status.stopped ? "⏸" : status.phase === "done" ? "✓" : "•"),
      h("div", {}, h("div", { class: "progress-activity" }, status.terminal && status.phase !== "done" && !running ? status.phase.toUpperCase().replaceAll("_", " ") : activity),
        h("h3", {}, label))));
    currentProgress.appendChild(h("div", { class: "progress-detail" }, currentStageDetail() ||
      (preparing ? "The agent is checking the environment and preparing the launch." : "Waiting for the next pipeline update.")));
    const detail = status.runtime_progress;
    if (detail) {
      currentProgress.appendChild(h("pre", { class: "progress-output" }, detail.message));
      if (detail.total) {
        currentProgress.appendChild(h("div", { class: "progress-count" },
          `Current operation: ${detail.completed} / ${detail.total} (${(100 * detail.completed / detail.total).toFixed(1)}%)`));
        currentProgress.appendChild(h("progress", { max: detail.total, value: detail.completed, "aria-label": "Current operation progress" }));
      }
      currentProgress.appendChild(h("div", { class: "note" }, `Latest output · ${detail.source}`));
    }
    currentProgress.appendChild(h("div", { class: "note" },
      status.updated_at ? `Stage updated ${new Date(status.updated_at).toLocaleTimeString()} · live status refresh every second` : "Live status refresh every second"));
  }

  function renderTiles() {
    clear(tiles);
    const best = status.best_so_far || {};
    const elapsed = status.alive && status.started_at ? Math.max(status.elapsed_seconds || 0, (Date.now() - new Date(status.started_at).getTime()) / 1000) : status.elapsed_seconds;
    const tile = (k, v, s) => h("div", { class: "tile" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v), s ? h("div", { class: "s" }, s) : null);
    tiles.appendChild(tile("Stage", status.phase === "not_started" ? "–" : PHASES.find(([p]) => p === (status.display_phase || status.phase))?.[1] || status.phase, currentStageDetail() || null));
    const cost = status.llm_cost || {};
    tiles.appendChild(tile("Pipeline LLM cost", cost.known_usd != null ? `≈ $${Number(cost.known_usd).toFixed(4)}` : "–",
      cost.known_usd == null ? "No priced usage available yet" : `${cost.complete ? "Recorded usage" : "Known subtotal · partial usage"} · ${cost.tokens || 0} tokens · refresh every second`));
    tiles.appendChild(tile("Search", status.total ? `${status.evaluated ?? 0} / ${status.total}` : "–",
      baselineValue() !== null ? `screening baseline ${fmtMetric(baselineValue())}` : "candidates"));
    tiles.appendChild(tile("Accuracy gap", best.accuracy_gap != null ? `${(best.accuracy_gap * 100).toFixed(2)}%` : "–",
      `threshold ${(gapThreshold * 100).toFixed(1)}% (real accuracy gate)`));
    tiles.appendChild(tile("Throughput gain", best.perf_gain != null ? `${Number(best.perf_gain).toFixed(2)}x` : "–",
      args.target_gain ? `target ${args.target_gain}x` : (args.performance_mode || "performance off")));
    tiles.appendChild(tile("Elapsed", elapsed != null ? fmtDuration(elapsed) : "–", status.started_at ? `started ${new Date(status.started_at).toLocaleTimeString()}` : null));
  }

  function finalReportBody(markdown, diagnosticsOpen) {
    const body = h("div", { class: "md" }, md(markdown));
    const notes = [...body.querySelectorAll(".mdh2")].find((heading) => heading.textContent === "Data Quality Notes");
    if (!notes) return body;
    const content = h("div", { class: "report-diagnostic-content" });
    let next = notes.nextElementSibling;
    while (next && !next.matches(".mdh1, .mdh2")) {
      const following = next.nextElementSibling;
      content.appendChild(next);
      next = following;
    }
    const warnings = finalReport.warnings || [];
    const latest = warnings[warnings.length - 1] || "";
    const cause = latest.split(/\r?\n/).map((line) => line.match(/\b(?:[\w.]*Error|[\w.]*Exception):\s*.+/)?.[0]).find(Boolean);
    notes.replaceWith(h("div", {},
      latest ? h("div", { class: "report-warning-summary" }, briefDetail(cause || latest)) : null,
      h("details", { class: "report-diagnostics", open: diagnosticsOpen },
        h("summary", {}, "Warnings and diagnostic details", warnings.length ? ` · ${warnings.length} warning(s)` : ""), content)));
    return body;
  }

  function finalReportReady() {
    return finalReport && status.terminal && (!status.report_status || status.report_status === "complete");
  }

  async function renderFinal() {
    if (!finalReportReady()) {
      finalRequest++;
      renderedFinal = null;
      clear(finalBox);
      return;
    }
    if (renderedFinal === finalReport) return;
    renderedFinal = finalReport;
    const requestId = ++finalRequest;
    let markdown = "";
    try {
      const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/artifacts/final.md`);
      markdown = res.ok ? await res.text() : "";
    } catch { /* keep empty */ }
    if (requestId !== finalRequest || !finalReportReady()) return;
    const diagnosticsOpen = Boolean(finalBox.querySelector(".report-diagnostics")?.open);
    clear(finalBox);
    finalBox.appendChild(h("section", { class: "card summary-card" },
      h("div", { class: "inline", style: "justify-content:space-between" },
        h("h3", { style: "margin:0" }, "quark-quant-perf final report"),
        h("div", { class: "inline" }, ...["final.md", "final.json", "session_report.md", "session_breakdown.json"].map((name) =>
          h("a", { href: `/api/runs/${encodeURIComponent(runId)}/artifacts/${name}`, download: "" }, h("button", { class: "small" }, name))))),
      markdown ? finalReportBody(markdown, diagnosticsOpen) : h("div", { class: "muted" }, "final.md not available yet.")));
  }

  let sortKey = "rank";
  let sortAsc = true;
  function renderTable() {
    clear(tableBox);
    const rows = results?.all_results || [];
    if (!rows.length) { tableBox.appendChild(h("div", { class: "muted" }, "No evaluated candidates yet.")); return; }
    const m = metricName();
    const parts = partitionsOf(rows);
    const cols = [
      { key: "rank", label: "Rank", num: true, get: (r) => r.rank },
      { key: "metric", label: m, num: true, get: (r) => r.metrics?.[m] },
      { key: "rel", label: "Δ vs baseline", num: true, get: (r) => r.relative_change?.[m] },
      { key: "valid", label: "Result", get: (r) => (r.is_valid ? 1 : 0) },
      ...(rows.some((r) => r.roofline_score != null) ? [{ key: "roofline", label: "Roofline score", num: true, get: (r) => r.roofline_score }] : []),
      ...parts.map((p) => ({ key: `p:${p}`, label: p, get: (r) => r.config?.[`${p}_mode`] })),
    ];
    const col = cols.find((c) => c.key === sortKey) || cols[0];
    const sorted = [...rows].sort((a, b) => {
      const va = col.get(a), vb = col.get(b);
      const cmp = va === vb ? 0 : va === undefined || va === null ? 1 : vb === undefined || vb === null ? -1 : va < vb ? -1 : 1;
      return sortAsc ? cmp : -cmp;
    });
    // ★ marks the accepted checkpoint's config; the search winner is labelled separately when the accuracy gate rejected it.
    const bestCfg = JSON.stringify(results.accepted_config ?? results.best_config);
    const winnerCfg = JSON.stringify(results.best_config);
    const thead = h("tr", {}, cols.map((c) => h("th", {
      class: `${c.num ? "num " : ""}${c.key === sortKey ? `sorted${sortAsc ? " asc" : ""}` : ""}`,
      onclick: () => { if (sortKey === c.key) sortAsc = !sortAsc; else { sortKey = c.key; sortAsc = true; } renderTable(); },
    }, c.label)), h("th", {}, ""));
    const tbody = h("tbody");
    for (const r of sorted) {
      const isBest = JSON.stringify(r.config) === bestCfg;
      const isRejectedWinner = !isBest && JSON.stringify(r.config) === winnerCfg;
      tbody.appendChild(h("tr", { class: isBest ? "best" : "" },
        h("td", { class: "num" }, r.rank),
        h("td", { class: "num" }, fmtMetric(r.metrics?.[m])),
        h("td", { class: "num" }, fmtPct(r.relative_change?.[m])),
        h("td", {}, r.is_valid ? h("span", { class: "pass" }, "✓ pass") : h("span", { class: "fail" }, "✕ fail")),
        rows.some((x) => x.roofline_score != null) ? h("td", { class: "num" }, r.roofline_score != null ? Number(r.roofline_score).toFixed(3) : "–") : null,
        parts.map((p) => h("td", {}, chip(r.config?.[`${p}_mode`]))),
        h("td", {}, isBest ? h("strong", {}, "★ accepted") : isRejectedWinner ? h("span", { class: "muted" }, "screening winner (failed accuracy gate)") : "")));
    }
    tableBox.appendChild(h("table", {}, h("thead", {}, thead), tbody));
  }

  function renderCharts() {
    const rows = results?.all_results || [];
    const m = metricName();
    const bestCfg = JSON.stringify(results?.accepted_config ?? results?.best_config);
    const parts = partitionsOf(rows);
    const points = rows.filter((r) => typeof r.metrics?.[m] === "number").map((r) => ({
      rank: r.rank, roof: r.roofline_score, y: r.metrics[m], pass: r.is_valid,
      best: JSON.stringify(r.config) === bestCfg, row: r,
    }));
    const tip = (p) => [
      h("div", { class: "tv" }, `${fmtMetric(p.y)} ${m}`),
      h("div", { class: "tl" }, `rank ${p.rank} · ${p.pass ? "✓ pass" : "✕ fail"}${p.best ? " · ★ accepted" : ""} · ${fmtPct(p.row.relative_change?.[m])}`),
      h("div", { style: "margin-top:4px" }, parts.map((part) => h("div", {}, h("span", { class: "tl" }, `${part}: `), chip(p.row.config?.[`${part}_mode`])))),
    ];
    const common = { yLabel: m, baseline: baselineValue(), passLine: passLine(), higherBetter: higherBetter(), tooltip: tip };
    if (!points.length) {
      clear(chartRank).appendChild(h("div", { class: "muted" }, "Candidate results appear here as the search evaluates them."));
      clear(chartRoof).appendChild(h("div", { class: "muted" }, "Roofline scores appear once candidates are evaluated."));
      return;
    }
    clear(chartRank).appendChild(dotChart({
      ...common, points: points.map((p) => ({ ...p, x: p.rank })), xLabel: "candidate (evaluation order)", integerX: true,
      xDomain: [0.5, Math.max(results?.total_configs_available || 1, ...points.map((p) => p.rank)) + 0.5],
    }));
    const roofPoints = points.filter((p) => typeof p.roof === "number").map((p) => ({ ...p, x: p.roof }));
    roofCard.hidden = !roofPoints.length;
    clear(chartRoof).appendChild(roofPoints.length
      ? dotChart({ ...common, points: roofPoints, xLabel: "Roofline decode score (higher = faster)", xDomain: [-0.05, 1.05] })
      : h("div", { class: "muted" }, "Roofline scores appear once candidates are evaluated."));
  }

  function lineMatches(line, mode) {
    if (mode === "warn") return /WARNING|ERROR|Error|Traceback|Exception/.test(line);
    if (mode === "quark") return /Quark Quant-Perf|quant_perf|QUARK/.test(line);
    return true;
  }
  function logLineEl(line) {
    const cls = /ERROR|Traceback|Error:/.test(line) ? "le" : /WARNING/.test(line) ? "lw" : null;
    return cls ? h("span", { class: cls }, `${line}\n`) : document.createTextNode(`${line}\n`);
  }
  function renderLog() {
    clear(logPre);
    const mode = logFilter.value;
    const frag = document.createDocumentFragment();
    for (const line of logLines) if (lineMatches(line, mode)) frag.appendChild(logLineEl(line));
    logPre.appendChild(frag);
    if (autoScroll.checked) logPre.scrollTop = logPre.scrollHeight;
  }
  function appendLog(text) {
    const lines = text.split("\n");
    logLines.push(...lines);
    const overflow = logLines.length - MAX_LOG_LINES;
    if (overflow > 0) { logLines.splice(0, overflow); renderLog(); return; }
    const mode = logFilter.value;
    const frag = document.createDocumentFragment();
    for (const line of lines) if (lineMatches(line, mode)) frag.appendChild(logLineEl(line));
    logPre.appendChild(frag);
    if (autoScroll.checked) logPre.scrollTop = logPre.scrollHeight;
  }

  async function cancel() {
    if (!confirm("Cancel this run? The agent is asked to stop the search; after 30 s the server stops it.")) return;
    cancelBtn.disabled = true;
    try { await api(`/api/runs/${encodeURIComponent(runId)}/cancel`, { method: "POST" }); } catch (err) { alert(err.message); }
    cancelBtn.disabled = false;
  }
  async function interrupt() {
    try { await api(`/api/runs/${encodeURIComponent(runId)}/interrupt`, { method: "POST" }); } catch (err) { alert(err.message); }
  }
  async function reattach() {
    reattachBtn.disabled = true;
    try { await api(`/api/runs/${encodeURIComponent(runId)}/reattach`, { json: {} }); } catch (err) { alert(err.message); }
    reattachBtn.disabled = false;
  }

  renderStatus();
  renderSummary();
  renderTable();
  renderCharts();

  // --- live updates ---------------------------------------------------------------------------

  const source = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
  source.addEventListener("status", (e) => { status = JSON.parse(e.data); renderStatus(); renderCharts(); });
  source.addEventListener("result", (e) => { results = JSON.parse(e.data); renderTiles(); renderTable(); renderCharts(); });
  source.addEventListener("log", (e) => appendLog(e.data));
  source.addEventListener("agent_state", (e) => { agentState = JSON.parse(e.data); agent.renderState(); renderHeader(); renderProgress(); });
  source.addEventListener("transcript", (e) => agent.replay(JSON.parse(e.data)));
  source.addEventListener("agent", (e) => agent.append(JSON.parse(e.data)));
  source.addEventListener("summary", (e) => { summary = JSON.parse(e.data); renderSummary(); });
  source.addEventListener("final", (e) => { finalReport = JSON.parse(e.data); renderFinal(); });
  const ticker = setInterval(() => { if (status.alive) renderTiles(); }, 5000);
  state.cleanup.push(() => source.close(), () => clearInterval(ticker));
}

// ---------------------------------------------------------------------------------------------
// Agent panel, cards, summary
// ---------------------------------------------------------------------------------------------

const AGENT_STATE_LABEL = {
  starting: "starting", running: "running", idle: "idle", finished: "finished",
  error: "error", detached: "detached",
};

function agentBadge(agent) {
  const st = agent.state || "not started";
  const cls = st === "finished" ? "done" : st === "error" ? "failed" : st === "detached" || st === "idle" ? "cancelled" : "running";
  const icon = { finished: "✓", error: "✕", detached: "⏸", idle: "…" }[st] || "";
  return h("span", { class: `badge ${cls}` }, h("span", { class: "dot" }), icon ? `${icon} ` : "", AGENT_STATE_LABEL[st] || st);
}

/** Minimal markdown → DOM (headings, lists, code fences, inline code, bold, italic). Never uses innerHTML. */
function md(text) {
  const frag = document.createDocumentFragment();
  const inline = (line, parent) => {
    const re = /(`[^`]+`|\*\*[^*]+\*\*|\*[^*\s][^*]*\*)/g;
    let last = 0;
    for (const m of line.matchAll(re)) {
      if (m.index > last) parent.appendChild(document.createTextNode(line.slice(last, m.index)));
      const tok = m[0];
      if (tok.startsWith("`")) parent.appendChild(h("code", {}, tok.slice(1, -1)));
      else if (tok.startsWith("**")) parent.appendChild(h("strong", {}, tok.slice(2, -2)));
      else parent.appendChild(h("em", {}, tok.slice(1, -1)));
      last = m.index + tok.length;
    }
    if (last < line.length) parent.appendChild(document.createTextNode(line.slice(last)));
    return parent;
  };
  const lines = String(text || "").split("\n");
  let list = null;
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.startsWith("```")) {
      const code = [];
      for (i++; i < lines.length && !lines[i].startsWith("```"); i++) code.push(lines[i]);
      frag.appendChild(h("pre", { class: "mdcode" }, code.join("\n")));
      list = null;
      continue;
    }
    if (/^\s*\|.*\|\s*$/.test(line)) {
      const rows = [];
      for (; i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i]); i++) rows.push(lines[i]);
      i--;
      const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const body = rows.filter((r) => !/^\s*\|[\s:|-]+\|\s*$/.test(r));
      const table = h("table", { class: "mdtable" });
      body.forEach((r, k) => table.appendChild(h("tr", {}, cells(r).map((c) => inline(c, h(k === 0 ? "th" : "td"))))));
      frag.appendChild(h("div", { class: "table-wrap" }, table));
      list = null;
      continue;
    }
    const bullet = line.match(/^\s*(?:[-*]|\d+\.)\s+(.*)$/);
    if (bullet) {
      if (!list) { list = h(/^\s*\d+\./.test(line) ? "ol" : "ul"); frag.appendChild(list); }
      list.appendChild(inline(bullet[1], h("li")));
      continue;
    }
    list = null;
    const heading = line.match(/^(#{1,4})\s+(.*)$/);
    if (heading) { frag.appendChild(inline(heading[2], h("div", { class: `mdh mdh${heading[1].length}` }))); continue; }
    if (line.trim() === "") continue;
    frag.appendChild(inline(line, h("p")));
  }
  return frag;
}

const shortTool = (name) => name.replace(/^mcp__quarkui__/, "");

function toolSummary(name, input) {
  const tool = shortTool(name);
  if (tool === "Bash") return input.command || "";
  if (tool === "report_phase") return `${input.phase}: ${input.message || ""}`;
  if (tool === "wait_for_run") return `timeout ${input.timeout_s ?? 270}s`;
  if (["Read", "Write"].includes(tool)) return input.file_path || "";
  if (["Grep", "Glob"].includes(tool)) return `${input.pattern || ""} ${input.path || ""}`;
  if (tool === "Skill") return input.skill || input.command || JSON.stringify(input);
  if (tool === "ask_user") return input.question || "";
  if (tool === "report_summary") return `verdict: ${input.verdict}`;
  if (tool === "suggest_next_run") return JSON.stringify(input.changes || {});
  return JSON.stringify(input);
}

function resultSummary(name, text, isError) {
  if (isError) return text.split("\n")[0].slice(0, 160);
  if (shortTool(name) === "wait_for_run") {
    try {
      const r = JSON.parse(text);
      return `${r.event} · ${r.phase} · ${r.evaluated}/${r.total ?? "?"} evaluated${r.error ? ` · ${r.error}` : ""}`;
    } catch { /* fall through */ }
  }
  const first = text.split("\n")[0];
  return first.length > 160 ? `${first.slice(0, 160)}…` : first;
}

function agentPanel(runId, health, getState) {
  const convo = h("div", { class: "convo", "aria-live": "polite" });
  const cards = h("div", { class: "cards" });
  const tiles = h("div", { class: "agent-tiles" });
  const timeline = h("ol", { class: "timeline" });
  const input = h("textarea", { rows: 2, placeholder: "Message the agent (Enter to send, Shift+Enter for a new line)" });
  const sendBtn = h("button", { class: "primary", onclick: send }, "Send");
  const follow = h("input", { type: "checkbox", checked: true });
  const toolRows = new Map();
  const element = h("section", { class: "card agent-panel" },
    h("div", { class: "inline", style: "justify-content:space-between;margin-bottom:8px" },
      h("h3", { style: "margin:0" }, "Agent"),
      h("label", { class: "check", style: "font-weight:400" }, follow, "Follow")),
    h("div", { class: "agent-grid" },
      h("div", { class: "agent-main" }, cards, convo, h("div", { class: "chat" }, input, sendBtn)),
      h("aside", { class: "agent-side" }, tiles, h("h4", {}, "Activity"), timeline)));

  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); send(); } });

  async function send() {
    const text = input.value.trim();
    if (!text) return;
    sendBtn.disabled = true;
    try {
      await api(`/api/runs/${encodeURIComponent(runId)}/messages`, { json: { text } });
      input.value = "";
    } catch (err) { alert(err.message); }
    sendBtn.disabled = false;
  }

  function scroll() { if (follow.checked) convo.scrollTop = convo.scrollHeight; }

  function append(ev) {
    let node = null;
    if (ev.type === "user") {
      node = ev.initial || ev.reattach
        ? h("details", { class: "msg system" }, h("summary", {}, ev.initial ? "Task prompt sent to the agent" : "Reattach message"), h("pre", { class: "mdcode" }, ev.text))
        : h("div", { class: "msg user" }, h("div", { class: "who" }, "You"), md(ev.text));
    } else if (ev.type === "text") {
      node = h("div", { class: "msg assistant" }, h("div", { class: "who" }, `Agent · ${ev.model || ""}`), md(ev.text));
    } else if (ev.type === "tool_use") {
      const status = h("span", { class: "tool-status muted" }, "…");
      const policy = h("span", { class: "tool-policy" });
      const body = h("div", { class: "tool-body" }, h("pre", { class: "mdcode" }, JSON.stringify(ev.input, null, 2)));
      node = h("details", { class: "tool" },
        h("summary", {}, h("span", { class: "tool-name" }, shortTool(ev.name)), " ", h("span", { class: "tool-arg mono" }, toolSummary(ev.name, ev.input)), " ", policy, " ", status),
        body);
      toolRows.set(ev.id, { name: ev.name, status, policy, body, node });
    } else if (ev.type === "tool_result") {
      const row = toolRows.get(ev.tool_use_id);
      if (row) {
        row.status.textContent = `${ev.is_error ? "✕" : "✓"} ${resultSummary(row.name, ev.text || "", ev.is_error)}`;
        row.status.className = `tool-status ${ev.is_error ? "fail" : "muted"}`;
        row.body.appendChild(h("pre", { class: "mdcode" }, (ev.text || "") + (ev.truncated ? "\n… (truncated; full text in transcript.jsonl)" : "")));
        if (ev.is_error) row.node.classList.add("error");
      }
    } else if (ev.type === "policy") {
      const row = ev.tool_use_id ? toolRows.get(ev.tool_use_id) : null;
      const label = `${ev.decision === "allow" ? "✓" : ev.decision === "deny" ? "✕" : "?"} ${ev.decision}${ev.rule ? ` · ${ev.rule}` : ""}`;
      if (row) {
        row.policy.textContent = label;
        row.policy.className = `tool-policy ${ev.decision}`;
        row.policy.title = ev.reason || "";
      } else if (ev.decision !== "allow" || ev.rule === "user") {
        node = h("div", { class: `msg policy ${ev.decision}` }, `Policy ${label}: `, h("span", { class: "mono" }, toolSummary(ev.tool, ev.input || {})), ` — ${ev.reason || ""}`);
      }
    } else if (ev.type === "system") {
      node = h("div", { class: "msg system" }, ev.text);
    } else if (ev.type === "answer") {
      node = h("div", { class: "msg user" }, h("div", { class: "who" }, "You answered"), `${ev.answer}`);
    } else if (ev.type === "result") {
      node = h("div", { class: "msg turn" }, `turn ended · ${ev.subtype}${ev.cost_usd != null ? ` · $${Number(ev.cost_usd).toFixed(4)}` : ""} · ${ev.num_turns} turns`);
    }
    if (node) { convo.appendChild(node); scroll(); }
  }

  function replay(events) {
    clear(convo);
    toolRows.clear();
    events.forEach(append);
  }

  function renderState() {
    const st = getState();
    clear(tiles);
    const tile = (k, v, s) => h("div", { class: "tile" }, h("div", { class: "k" }, k), h("div", { class: "v" }, v), s ? h("div", { class: "s" }, s) : null);
    tiles.appendChild(tile("State", agentBadge(st), st.activity ? `activity: ${st.activity}` : st.error || null));
    const modelSelect = h("select", {
      disabled: !st.connected,
      onchange: async (e) => {
        try { await api(`/api/runs/${encodeURIComponent(runId)}/model`, { json: { model: e.target.value } }); } catch (err) { alert(err.message); }
      },
    }, (health.models?.length ? health.models : [st.model]).map((m) => h("option", { value: m, selected: m === st.model }, m)));
    tiles.appendChild(tile("Model", modelSelect, (st.model_history || []).length > 1 ? `${st.model_history.length - 1} switch(es)` : null));
    tiles.appendChild(tile("Agent cost", `${st.cost_is_estimate ? "≈ " : ""}$${Number(st.live_cost_usd ?? st.total_cost_usd ?? 0).toFixed(4)}`,
      `${st.num_turns || 0} turns · ${st.cost_is_estimate ? (st.cost_partial ? "live known subtotal" : "live token estimate") : "SDK reported cost"} · updates after each API response`));
    clear(timeline);
    for (const t of st.timeline || []) {
      timeline.appendChild(h("li", {}, h("strong", {}, t.phase), " ", h("span", { class: "muted" }, new Date(t.at).toLocaleTimeString()), h("div", {}, t.message)));
    }
    renderCards(st.pending || []);
    sendBtn.disabled = false;
    input.placeholder = st.connected ? "Message the agent (Enter to send, Shift+Enter for a new line)" : "Message the agent (the session is resumed first)";
  }

  function renderCards(pending) {
    clear(cards);
    for (const card of pending) {
      if (card.kind === "approval") {
        const req = card.request || {};
        const decide = async (decision, message) => {
          try { await api(`/api/runs/${encodeURIComponent(runId)}/approvals/${encodeURIComponent(card.id)}`, { json: { decision, message } }); } catch (err) { alert(err.message); }
        };
        cards.appendChild(h("div", { class: "pending-card approval" },
          h("div", {}, h("strong", {}, "Approval needed · "), req.tool_name, " — ", h("span", { class: "muted" }, `${req.reason} (${req.rule})`)),
          h("pre", { class: "mdcode" }, req.tool_input?.command || JSON.stringify(req.tool_input, null, 2)),
          h("div", { class: "inline" },
            h("button", { class: "primary", onclick: () => decide("allow") }, "Approve"),
            h("button", { class: "danger", onclick: () => decide("deny") }, "Deny"),
            h("button", { onclick: () => { const m = prompt("Message for the agent:"); if (m !== null) decide("deny", m); } }, "Deny with message…"))));
      } else if (card.kind === "question") {
        const answer = async (choice, text) => {
          try { await api(`/api/runs/${encodeURIComponent(runId)}/answers/${encodeURIComponent(card.id)}`, { json: { choice, text } }); } catch (err) { alert(err.message); }
        };
        const free = h("input", { type: "text", placeholder: "Your answer" });
        cards.appendChild(h("div", { class: "pending-card question" },
          h("div", {}, h("strong", {}, "The agent asks: "), card.question),
          h("div", { class: "inline", style: "flex-wrap:wrap" }, (card.options || []).map((o) => h("button", { onclick: () => answer(o, free.value) }, o))),
          card.allow_free_text ? h("div", { class: "inline" }, free, h("button", { class: "primary", onclick: () => answer(null, free.value) }, "Send answer")) : null));
      }
    }
  }

  return { element, append, replay, renderState };
}

function summaryCard(runId, summary, results) {
  const verdict = summary.verdict;
  const vcls = { done: "done", perf_failed: "warn", failed: "failed", base_unhealthy: "failed", cancelled: "cancelled", stopped: "warn" }[verdict] || "running";
  const vicon = { done: "✓", perf_failed: "!", failed: "✕", base_unhealthy: "✕", cancelled: "■", stopped: "⏸" }[verdict] || "";
  const best = summary.best_config;
  const winner = summary.screening_winner;
  const parts = best ? partitionsOf([{ config: best }]) : [];
  const winnerParts = winner ? partitionsOf([{ config: winner }]) : [];
  return h("section", { class: "card summary-card" },
    h("div", { class: "inline", style: "justify-content:space-between" },
      h("h3", { style: "margin:0" }, "Agent summary"),
      verdict ? h("span", { class: `badge ${vcls}` }, h("span", { class: "dot" }), `${vicon} ${verdict.replace("_", " ")}`) : null),
    best ? h("div", { class: "best-config" }, h("span", { class: "muted" }, "Accepted config: "), parts.map((p) => h("span", { class: "kv" }, `${p}: `, chip(best[`${p}_mode`])))) : null,
    winner ? h("div", { class: "best-config" }, h("span", { class: "muted" }, "Screening winner (failed the accuracy gate): "), winnerParts.map((p) => h("span", { class: "kv" }, `${p}: `, chip(winner[`${p}_mode`])))) : null,
    summary.observations?.length ? h("ul", { class: "observations" }, summary.observations.map((o) => h("li", {}, md(o)))) : null,
    summary.analysis_markdown ? h("details", { class: "analysis", open: true }, h("summary", {}, "Analysis"), h("div", { class: "md" }, md(summary.analysis_markdown))) : null,
    (summary.suggestions || []).length ? h("div", { class: "suggestions" },
      h("h4", {}, "Suggested next runs"),
      summary.suggestions.map((sg, i) => h("div", { class: "suggestion-row" },
        h("div", {}, Object.entries(sg.changes || {}).map(([k, v]) => h("span", { class: "kv mono" }, `${k} = ${JSON.stringify(v)}`))),
        h("div", { class: "muted" }, sg.rationale),
        h("button", { class: "primary small", onclick: () => { location.hash = `#/new?clone=${encodeURIComponent(runId)}&suggestion=${i}`; } }, "Apply suggestion (opens a pre-filled form)")))) : null);
}

// ---------------------------------------------------------------------------------------------
// SVG dot chart (single y-axis; pass/fail as status with shape + label, never color alone)
// ---------------------------------------------------------------------------------------------

function dotChart({ points, xLabel, yLabel, xDomain, integerX = false, baseline, passLine, higherBetter, tooltip: tip }) {
  const W = 560, H = 300, M = { top: 16, right: 92, bottom: 42, left: 56 };
  const iw = W - M.left - M.right, ih = H - M.top - M.bottom;
  const ys = points.map((p) => p.y).concat([baseline, passLine].filter((v) => typeof v === "number"));
  let [y0, y1] = ys.length ? [Math.min(...ys), Math.max(...ys)] : [0, 1];
  const pad = (y1 - y0 || Math.abs(y1) || 1) * 0.12;
  y0 -= pad; y1 += pad;
  const sx = (x) => M.left + ((x - xDomain[0]) / (xDomain[1] - xDomain[0])) * iw;
  const sy = (y) => M.top + (1 - (y - y0) / (y1 - y0)) * ih;

  const svg = h("svg:svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${yLabel} by ${xLabel}` });
  // Pass region band.
  if (typeof passLine === "number") {
    const top = higherBetter ? sy(y1) : sy(passLine);
    const bottom = higherBetter ? sy(passLine) : sy(y0);
    svg.appendChild(h("svg:rect", { class: "band", x: M.left, y: top, width: iw, height: Math.max(0, bottom - top) }));
  }
  // Grid + y ticks.
  const grid = h("svg:g", { class: "grid" });
  const axis = h("svg:g", { class: "axis" });
  for (let i = 0; i <= 4; i++) {
    const v = y0 + ((y1 - y0) * i) / 4;
    grid.appendChild(h("svg:line", { x1: M.left, x2: M.left + iw, y1: sy(v), y2: sy(v) }));
    axis.appendChild(h("svg:text", { x: M.left - 8, y: sy(v) + 4, "text-anchor": "end" }, v.toFixed(3)));
  }
  // X ticks.
  const xticks = [];
  if (integerX) {
    const lo = Math.ceil(xDomain[0]), hi = Math.floor(xDomain[1]);
    const step = Math.max(1, Math.ceil((hi - lo + 1) / 12));
    for (let x = lo; x <= hi; x += step) xticks.push(x);
  } else {
    for (let i = 0; i <= 5; i++) xticks.push(i / 5);
  }
  for (const x of xticks) axis.appendChild(h("svg:text", { x: sx(x), y: M.top + ih + 16, "text-anchor": "middle" }, integerX ? x : x.toFixed(1)));
  axis.appendChild(h("svg:text", { class: "axis-title", x: M.left + iw / 2, y: H - 6, "text-anchor": "middle" }, xLabel));
  axis.appendChild(h("svg:text", { class: "axis-title", x: 12, y: M.top + ih / 2, transform: `rotate(-90 12 ${M.top + ih / 2})`, "text-anchor": "middle" }, yLabel));
  svg.appendChild(grid);
  svg.appendChild(axis);

  // Reference lines, labeled directly at the right edge.
  const refs = h("svg:g", { class: "ref" });
  const refLabels = [];
  if (typeof baseline === "number") refLabels.push([baseline, `baseline ${baseline.toFixed(4)}`]);
  if (typeof passLine === "number") refLabels.push([passLine, `pass ${higherBetter ? "≥" : "≤"} ${passLine.toFixed(4)}`]);
  let lastY = null;
  for (const [v, label] of refLabels.sort((a, b) => b[0] - a[0])) {
    refs.appendChild(h("svg:line", { x1: M.left, x2: M.left + iw, y1: sy(v), y2: sy(v) }));
    let ty = sy(v) + 4;
    if (lastY !== null && ty - lastY < 13) ty = lastY + 13;  // avoid label collision
    refs.appendChild(h("svg:text", { x: M.left + iw + 6, y: ty }, label));
    lastY = ty;
  }
  svg.appendChild(refs);

  // Points: transparent 24px hit target, then the visible mark.
  for (const p of points) {
    const cx = sx(p.x), cy = sy(p.y);
    const hit = h("svg:circle", { class: "hit", cx, cy, r: 12, tabindex: 0, "aria-label": `rank ${p.rank}: ${p.y.toFixed(4)} ${p.pass ? "pass" : "fail"}` });
    const show = () => showTooltip(hit, ...tip(p));
    hit.addEventListener("pointerenter", show);
    hit.addEventListener("focus", show);
    hit.addEventListener("pointerleave", hideTooltip);
    hit.addEventListener("blur", hideTooltip);
    svg.appendChild(hit);
    svg.appendChild(h("svg:circle", { class: `pt ${p.pass ? "pass" : "fail"}`, cx, cy, r: 5, "pointer-events": "none" }));
    if (p.best) {
      svg.appendChild(h("svg:circle", { class: "pt best-ring", cx, cy, r: 9, "pointer-events": "none" }));
      svg.appendChild(h("svg:text", { class: "label", x: cx + 12, y: cy - 8 }, "★ accepted"));
    }
  }

  const legend = h("div", { class: "legend" },
    h("span", {}, h("i", { style: "background:var(--good)" }), "✓ pass"),
    h("span", {}, h("i", { style: "border:2px solid var(--critical);width:9px;height:9px" }), "✕ fail"),
    h("span", {}, "★ accepted"),
    h("span", {}, "- - reference lines"));
  return h("div", {}, svg, legend);
}

route();
