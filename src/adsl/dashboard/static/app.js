"use strict";

// Everything shown here may be model-written text: it only ever reaches the DOM as text nodes.

const POLL_MS = 2000;
const LIVE_POLL_MS = 1000;
const STAGE_NAMES = {
  validate_request: "Validate", triage: "Triage", prepare_tables: "Tables", library: "Papers", eda: "EDA", explore_data: "Explore", features: "Features", design: "Design", approval_gate: "Approval",
  execute_job: "Execute", evaluate_result: "Evaluate", expert_review: "Expert", critic_review: "Critic", submission: "Submission", retrospective: "Lessons", report: "Report",
  done: "Done",
};
const LOOP = ["design", "approval_gate", "execute_job", "evaluate_result", "expert_review"];
const STATUS = {
  running: ["▶", "info"], awaiting_approval: ["‖", "warning"], accepted: ["✓", "good"],
  rejected: ["✕", "serious"], inconclusive: ["≈", "warning"], needs_review: ["!", "warning"],
  failed: ["✕", "critical"], passed_validation: ["✓", "info"],
};
const STAGE_GLYPHS = { done: "✓", current: "●", pending: "○", skipped: "–", stopped: "✕" };
const SERIES = [["validation", "Validation"], ["holdout", "Holdout"], ["baseline", "Baseline"]];

const $ = (id) => document.getElementById(id);
const openState = new Map();
const KEY = "adsl-key"; // lets this page approve; "adsl ui --allow-approve" puts it in the address it opens
if (location.hash.startsWith("#key=")) {
  localStorage.setItem(KEY, location.hash.slice(5));
  history.replaceState(null, "", "#live");
}
const drafts = new Map(); // notes being written, by investigation
const refusals = new Map();
let selected = location.hash.slice(1);
let lastContact = null;
let problem = "";
let timer = 0;
let polling = false;
let latest = { list: null, detail: null, quota: null, queue: [], approvals: false, worker: false };

// DOM helpers ---------------------------------------------------------------

function fill(node, props, children) {
  for (const [name, value] of Object.entries(props)) {
    if (value !== null && value !== undefined && value !== false) node.setAttribute(name, value);
  }
  for (const child of children.flat(Infinity)) {
    if (child !== null && child !== undefined && child !== false) node.append(child);
  }
  return node;
}

const el = (tag, props = {}, ...children) => fill(document.createElement(tag), props, children);
const svg = (tag, props = {}, ...children) =>
  fill(document.createElementNS("http://www.w3.org/2000/svg", tag), props, children);

/** Reuse the children whose data did not change, so focus, scroll and open sections survive. */
function sync(container, items) {
  const existing = new Map([...container.children].map((node) => [node.dataset.key, node]));
  const focused = document.activeElement?.dataset?.focus;
  const nodes = items.filter(Boolean).map(({ key, data, build }) => {
    const sig = JSON.stringify(data);
    const old = existing.get(key);
    if (old && old.dataset.sig === sig) return old;
    const node = build(data);
    node.dataset.key = key;
    node.dataset.sig = sig;
    return node;
  });
  for (const node of existing.values()) if (!nodes.includes(node)) node.remove();
  nodes.forEach((node, index) => {
    if (container.children[index] !== node) container.insertBefore(node, container.children[index] || null);
  });
  if (focused && document.activeElement?.dataset?.focus !== focused) {
    container.querySelector(`[data-focus="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
  }
}

function collapsible(key, title, ...body) {
  const open = openState.get(key) ?? !["unused", "columns"].includes(key);
  const node = el("details", { class: "panel", open: open ? "" : null },
    el("summary", { "data-focus": key }, el("h3", {}, title)), ...body);
  node.addEventListener("toggle", () => openState.set(key, node.open));
  return node;
}

const panel = (title, ...body) => el("section", { class: "panel" }, el("h3", {}, title), ...body);

// Formatting ----------------------------------------------------------------

const label = (text) => String(text).replaceAll("_", " ");

function num(value) {
  if (value === null || value === undefined) return "–";
  if (typeof value === "string") return value;
  if (typeof value !== "number") return JSON.stringify(value);
  return Number.isInteger(value) ? String(value) : String(Number(value.toPrecision(4)));
}

function duration(seconds) {
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min ${s % 60} s`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
  return `${Math.floor(s / 86400)} d`;
}

const ago = (iso) => `${duration((Date.now() - Date.parse(iso)) / 1000)} ago`;
const since = (iso) => el("span", { "data-since": iso }, ago(iso));
const clock = (iso) => new Date(iso).toLocaleTimeString([], { hour12: false });
const moment = (iso) => new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });

function badge(status, text = label(status)) {
  const [glyph, tone] = STATUS[status] || ["?", "info"];
  return el("span", { class: `badge ${tone}` },
    el("span", { class: "glyph", "aria-hidden": "true" }, glyph), text);
}

const offlineTag = () =>
  el("span", { class: "tag", title: "Canned model replies; no model was called" }, "OFFLINE");

function table(headers, rows, className = "") {
  return el("div", { class: "scroll" },
    el("table", { class: className },
      el("thead", {}, el("tr", {}, headers.map((h) => el("th", { scope: "col" }, h)))),
      el("tbody", {}, rows.map((row) => el("tr", {}, row.map((cell) => el("td", {}, cell)))))));
}

// List and quota ------------------------------------------------------------

function renderList(rows) {
  sync($("list"), rows.map((row) => ({
    key: row.id,
    data: { ...row, selected: row.id === selected },
    build: (r) => el("li", {},
      el("a", { href: `#${r.id}`, "data-focus": `item-${r.id}`, "aria-current": r.selected ? "true" : null },
        el("span", { class: "title" }, r.title || r.id),
        el("span", { class: "row" }, badge(r.status), r.offline && offlineTag()),
        el("span", { class: "muted" },
          r.status === "running" ? `${STAGE_NAMES[r.stage] || r.stage}, saved ` : "updated ",
          since(r.updated)))),
  })));
}

function meter(text, used, max, shown) {
  const share = max > 0 ? Math.min(1, used / max) : 1;
  const tone = share >= 1 ? "critical" : share >= 0.8 ? "warning" : "info";
  return el("div", { class: "meter" },
    el("div", { class: "row spread" }, el("span", {}, text),
      el("span", {}, share >= 1 ? "cap reached: " : share >= 0.8 ? "near cap: " : "", shown)),
    svg("svg", { class: `bar ${tone}`, "aria-hidden": "true" },
      svg("rect", { class: "track", width: "100%", height: "6", rx: "3" }),
      svg("rect", { class: "fill", width: `${share * 100}%`, height: "6", rx: "3" })));
}

function renderQuota(quota) {
  sync($("quota"), [{
    key: "quota",
    data: quota,
    build: (q) => el("section", { class: "quota" },
      el("h2", {}, `Night of ${q.night}`),
      q.backends.map((b) => el("div", {},
        el("h3", {}, b.backend === "fake" ? "Offline (canned replies)" : b.backend),
        meter("Model calls", b.calls, q.max_calls, `${b.calls} of ${q.max_calls}`),
        meter("Run time", b.seconds, q.max_seconds,
          `${duration(b.seconds)} of ${duration(q.max_seconds)}`),
        b.backend !== "fake" && el("div", { class: "row spread" }, el("span", {}, "Tokens"),
          el("span", {}, `${count(b.input)} in, ${count(b.output)} out`))))),
  }]);
}

const count = (n) => n.toLocaleString("en-US");

function tokenUsage(t) {
  const most = Math.max(1, ...t.by.night.map((r) => r.input + r.output));
  const rows = (found, name) => found.map((r) => [name(r), count(r.calls), count(r.input), count(r.output)]);
  const by = (title, found, name = (r) => label(r.name)) =>
    panel(title, table([title.replace("By ", "").replace(/^./, (c) => c.toUpperCase()), "Calls", "Input", "Output"],
      rows(found, name), "numbers"));
  return el("div", { class: "primary" },
    el("header", {}, el("h2", {}, "Token usage"),
      el("p", { class: "muted" }, `Real model calls since the night of ${t.since}. Input includes what was `
        + "written to or read from the prompt cache. Offline runs use no tokens.")),
    !t.total?.calls ? panel("No real calls yet", el("p", {}, "Tokens appear here after the first one."))
      : [
        t.total.unknown > 0 && el("div", { class: "notice warning" },
          `${t.total.unknown} calls ended without reporting their tokens, so real use may be higher.`),
        panel("Total", el("p", {}, `${count(t.total.input)} input and ${count(t.total.output)} output tokens `
          + `in ${count(t.total.calls)} calls.`)),
        panel("By night", table(["Night", "Share of the busiest", "Calls", "Input", "Output"],
          t.by.night.map((r) => [r.name,
            svg("svg", { class: "bar info", "aria-hidden": "true" },
              svg("rect", { class: "fill", width: `${(r.input + r.output) / most * 100}%`, height: "6", rx: "3" })),
            count(r.calls), count(r.input), count(r.output)]), "numbers")),
        by("By investigation", t.by.investigation,
          (r) => el("a", { href: `#${r.id}`, "data-focus": `tokens-${r.id}` }, r.name)),
        by("By stage", t.by.stage),
        by("By model", t.by.model, (r) => r.name),
        el("p", { class: "muted" }, "One row per call, for a spreadsheet:"),
        el("code", { class: "command" }, "adsl tokens --csv tokens.csv"),
      ]);
}

function renderQueue(rows) {
  sync($("queue"), [rows.length > 0 && {
    key: "queue",
    data: rows,
    build: (found) => el("section", { class: "quota" },
      el("h2", {}, "Queue"),
      el("ul", { class: "queue" }, found.map((r) => el("li", {},
        el("strong", {}, `${r.id}. ${label(r.status)}`),
        ` ${r.kind === "approve" ? "approval of " : ""}${r.title}`,
        r.message && el("span", { class: "muted" }, ` (${r.message})`))))),
  }]);
}

// Office --------------------------------------------------------------------

const DOING = {
  thinking: ["pensando", "thinking"], working: ["corriendo un experimento", "running an experiment"],
  waiting: ["es tu turno", "it is your turn"], queued: ["en espera de turno", "next in line"], done: ["listo", "done"],
  stopped: ["vía descartada", "track dropped"], failed: ["el experimento falló", "the experiment failed"],
  idle: ["esperando tarea", "waiting for a task"],
};
const NOW = {
  validate_request: ["validando", "validating"], triage: ["leyendo", "reading"], prepare_tables: ["uniendo las tablas", "joining the tables"], library: ["buscando papers", "searching papers"], eda: ["midiendo los datos", "measuring the data"], explore_data: ["estudiando los datos", "studying the data"], features: ["planificando variables", "planning features"], design: ["planificando", "planning"],
  approval_gate: ["por aprobar", "to approve"], execute_job: ["corriendo", "running"], evaluate_result: ["midiendo", "measuring"],
  expert_review: ["en decisión experta", "expert deciding"], critic_review: ["en crítica", "under review"], submission: ["prediciendo el test", "predicting the test rows"], retrospective: ["sacando lecciones", "drawing lessons"],
  report: ["escribiendo informe", "writing the report"],
};

function crewList(people) {
  return el("details", { class: "panel" }, el("summary", { "data-focus": "crew" }, el("h3", {}, tr("El equipo, en palabras", "The team, in words"))),
    el("ul", { class: "crew" }, people.map((p) => {
      const active = ["thinking", "working", "waiting"].includes(p.doing);
      return el("li", { class: active ? "active" : null },
        el("strong", {}, p.name), p.track && p.track !== p.name && ` (${p.track})`,
        el("span", {}, ` ${tr(...DOING[p.doing])}`, p.since && [tr(", desde ", ", since "), sinceEs(p.since)]),
        p.result && el("span", {}, `, ${p.result}`),
        p.says && el("p", { class: "muted says", title: p.says }, p.says));
    })));
}

const sinceEs = (iso) => el("span", { "data-since": iso, "data-es": "" }, agoEs(iso));
const agoEs = (iso) => (inSpanish ? `hace ${duration((Date.now() - Date.parse(iso)) / 1000)}` : ago(iso));

/** The home page: one lab for every investigation, always on. */
function liveHeader({ active, pending, offline }) {
  return el("header", { class: "lab-header" }, el("h2", {}, tr("Laboratorio", "Laboratory")),
    active ? el("p", {}, tr("Ahora: ", "Now: "), el("a", { href: `#${active.id}`, "data-focus": "active" }, active.title),
      `, ${NOW[active.stage] ? tr(...NOW[active.stage]) : tr("terminada", "finished")}. `, pending ? `${pending} ${tr("en cola.", "in the queue.")}` : "", offline && [" ", offlineTag()],
      active.waiting && el("strong", {}, " ", tr(`En pausa hasta ${active.waiting}, a la espera de cupo.`, `Paused until ${active.waiting}, waiting for quota.`)))
      : el("p", { class: "muted" }, pending ? `${pending} ${tr("en cola. Para empezar: ", "in the queue. To start: ")}` : tr("Nadie tiene tareas. Encola una y corre ", "Nobody has a task. Queue one and run "),
        el("code", {}, "adsl work")));
}

/** The investigations as a kanban: one card each, in the column of what is being done with it. */
function liveBoard(d) {
  const { active } = d;
  const doing = (...stages) => (active?.status === "running" && stages.includes(active.stage)
    ? [{ id: active.id, title: active.title, detail: progress(active) }] : []);
  const pending = d.queue.filter((r) => r.status === "pending");
  return [
    { name: tr("En cola", "Queued"), color: "#9aa7b4", cards: pending.map((r) => ({ title: r.title, detail: `${tr("turno", "number")} ${r.id}` })) },
    { name: "Plan", color: "#4f8fd8", cards: doing("validate_request", "triage", "prepare_tables", "library", "eda", "explore_data", "features", "design") },
    { name: tr("Tu aprobación", "Your approval"), color: "#f0b429", cards: d.waiting.map((r) => ({ id: r.id, title: r.title, detail: tr("te espera a ti", "it waits for you") })) },
    { name: tr("Experimentos", "Experiments"), color: "#2fa58a", cards: doing("approval_gate", "execute_job", "evaluate_result") },
    { name: tr("Revisión", "Review"), color: "#8a63c9", cards: doing("expert_review", "critic_review", "submission", "retrospective", "report", "done") },
    { name: tr("Terminado", "Done"), color: "#7f8c99", cards: d.ended.map((r) => ({
      id: r.id, title: r.title, ...(OUTCOMES[r.status] || { detail: label(r.status) }) })) },
  ];
}

const OUTCOMES = {
  accepted: { get detail() { return tr("✓ aceptada", "✓ accepted"); }, color: "#48b36a" }, rejected: { get detail() { return tr("✕ rechazada", "✕ rejected"); }, color: "#e08a4f" },
  inconclusive: { get detail() { return tr("? no concluyente", "? inconclusive"); }, color: "#c9a93b" }, failed: { get detail() { return tr("✕ falló", "✕ failed"); }, color: "#d9534f" },
  needs_review: { get detail() { return tr("! requiere revisión", "! needs review"); }, color: "#e0a526" },
};



function approvals({ rows, canApprove }) {
  return el("div", { class: "notice warning" }, el("p", {}, tr("Esperan tu aprobación:", "Waiting for your approval:")),
    rows.map((r) => el("div", { class: canApprove ? "row" : null }, el("a", { href: `#${r.id}`, "data-focus": `wait-${r.id}` }, r.title),
      canApprove ? el("a", { class: "button", href: `#${r.id}`, "data-focus": `review-${r.id}` }, tr("Revisar y aprobar", "Review and approve"))
        : el("code", { class: "command" }, `adsl approve ${r.id}${r.offline ? " --offline" : ""}`))));
}

function outcomes(rows) {
  return panel(tr("Últimos resultados", "Latest results"), rows.length === 0 ? el("p", { class: "muted" }, tr("Todavía no hay.", "None yet."))
    : table([tr("Investigación", "Investigation"), tr("Resultado", "Result"), tr("Cuándo", "When"), tr("Motivo", "Why")], rows.map((r) => [
      el("a", { href: `#${r.id}`, "data-focus": `end-${r.id}` }, r.title),
      badge(r.status, OUTCOMES[r.status]?.detail.slice(2)), sinceEs(r.updated), r.reason || ""])));
}

function renderLive(host, d) {
  inSpanish = d.language === "es";
  document.title = "ADSL: Autonomous Data Science Lab";
  if (host.firstElementChild?.dataset.key !== "live") {
    const root = el("div", { class: "primary", lang: d.language });
    root.dataset.key = "live";
    host.replaceChildren(root);
  }
  const active = d.active && { id: d.active.id, title: d.active.title, stage: d.active.stage,
    waiting: d.active.waiting };
  const pending = d.queue.filter((r) => r.status === "pending").length;
  sync(host.firstElementChild, [
    { key: "live-header", data: { active, pending, offline: d.active?.offline }, build: liveHeader },
    { key: "office", data: 0, build: () => el("div", { class: "lab" }, Office.canvas) },
    d.waiting.length > 0 && { key: "approvals", data: { rows: d.waiting, canApprove: latest.approvals && !!localStorage.getItem(KEY) }, build: approvals },
    { key: "outcomes", data: d.ended, build: outcomes },
    { key: "crew", data: d.people, build: (people) => {
      const node = crewList(people);
      node.open = openState.get("crew") ?? false;
      node.addEventListener("toggle", () => openState.set("crew", node.open));
      return node;
    } },
  ]);
  Office.update(d.people, {
    board: liveBoard(d), pending, title: d.active?.title || "", mlflow: d.mlflow,
    logged: d.active?.logged || 0,
  });
}

/** Round and best value so far, for the card on the board. */
function progress(s) {
  const parts = [];
  if (s.iteration) parts.push(`${s.tracks ? tr("ronda", "round") : tr("iteración", "iteration")} ${s.iteration}/${s.max_iterations}`);
  const measured = (s.chart?.points || []).map((p) => p.validation).filter((v) => v !== null);
  if (measured.length) {
    const best = (s.chart.criterion?.op !== "<=" ? Math.max : Math.min)(...measured);
    parts.push(`${s.chart.metric} ${num(best)}`);
  }
  return parts.join(", ") || (NOW[s.stage] ? tr(...NOW[s.stage]) : "");
}

function reviewsPanel({ reviews, tracks }) {
  return panel("Expert decisions", reviews.map(({ round, review: r, note }) => el("div", { class: "decision" },
    el("h4", {}, `Round ${round}: ${r.decision === "continue" ? "keep going"
      : r.chosen_iteration ? `confirm iteration ${r.chosen_iteration} (${tracks[r.chosen_iteration - 1]})`
        : "finish without a candidate"}`),
    note && el("p", {}, el("strong", {}, "You asked: "), note),
    el("p", {}, r.summary),
    r.next_steps.length > 0 && [el("h5", {}, "Next"), el("ul", {}, r.next_steps.map((s) =>
      el("li", {}, el("strong", {}, `${s.track}: `), s.hypothesis)))],
    r.stopped.length > 0 && [el("h5", {}, "Stopped"), el("ul", {}, r.stopped.map((s) =>
      el("li", {}, el("strong", {}, `${s.track}: `), s.reason)))],
    r.lessons.length > 0 && [el("h5", {}, "Lessons"),
      el("ul", {}, r.lessons.map((text) => el("li", {}, text)))])).reverse());
}

// Detail --------------------------------------------------------------------

function header(s) {
  return el("header", {},
    el("div", { class: "row" }, el("h2", {}, s.title), badge(s.status), s.offline && offlineTag()),
    el("p", { class: "objective" }, s.objective),
    el("p", { class: "verdict" },
      el("strong", {}, s.verdict ? `Verdict: ${label(s.verdict)}. ` : "No verdict yet. "), s.reason || ""),
    el("p", { class: "muted facts" },
      el("span", {}, `Profile ${s.profile}`), el("span", {}, `Mode ${s.mode}`),
      s.follows && el("span", {}, "Continues ",
        el("a", { href: `#${s.follows}`, "data-focus": "follows" }, s.follows.slice(0, 8))),
      el("span", {}, `Started ${moment(s.created)}`),
      el("span", {}, "State saved ", since(s.updated))));
}

function pipeline({ stages, iteration, max, status, tracks }) {
  const unit = tracks ? "Round" : "Iteration";
  const step = ({ stage, status: state }) => {
    const word = state === "current" && status === "awaiting_approval" ? "waiting" : state;
    return el("li", { class: `stage ${state}`, "aria-current": state === "current" ? "step" : null },
      el("span", { class: "node", "aria-hidden": "true" }, STAGE_GLYPHS[state]),
      el("span", { class: "name" }, STAGE_NAMES[stage]),
      el("span", { class: "state" }, word));
  };
  const loop = stages.filter((s) => LOOP.includes(s.stage));
  const first = stages.findIndex((s) => s.stage === LOOP[0]);
  return el("section", { class: "pipeline", "aria-label": "Stages" },
    el("ol", {},
      stages.slice(0, first).map(step),
      el("li", { class: "loop" },
        el("span", { class: "loop-label" },
          iteration ? `${unit} ${iteration} of ${max}` : `Up to ${max} ${unit.toLowerCase()}s`),
        el("ol", {}, loop.map(step))),
      stages.slice(first + loop.length).map(step)));
}

function approvalCommand(n) {
  const command = `adsl approve ${n.id}${n.offline ? " --offline" : ""}`;
  const code = el("code", { class: "command", tabindex: "0", "data-focus": "command" }, command);
  code.addEventListener("focus", () => getSelection().selectAllChildren(code));
  return el("div", { class: "notice warning" },
    el("p", {}, n.stage === "expert_review"
      ? "The expert has decided and waits for you. Review it below, then run this in the ADSL home:"
      : n.stage === "library" ? "These searches would leave this machine, to arXiv and OpenAlex. If they are fine, run this in the ADSL home:"
      : "Waiting for your approval. Review the design below, then run this in the ADSL home:"),
    n.stage === "library" && el("ul", {}, n.queries.map((q) => el("li", {}, q))),
    code,
    n.stage === "library" && el("p", {}, "To continue without papers, add ", el("code", {}, "--no-papers"), "."),
    (n.tracks > 0 || n.stage === "library") && el("p", {}, "To change course, add ",
      el("code", {}, '--note "what you want instead"'), "."));
}

/** What waits for the person, in short: they approve this, not a title. */
function proposal(n) {
  if (n.stage === "library") {
    return [el("p", {}, tr("Estas búsquedas saldrían de este equipo hacia arXiv y OpenAlex:", "These searches would leave this machine, to arXiv and OpenAlex:")),
      el("ul", {}, n.queries.map((q) => el("li", {}, q)))];
  }
  const steps = (items) => el("ul", {}, items.map(([name, text]) => el("li", {}, name && el("strong", {}, `${name}: `), text)));
  if (n.stage === "expert_review") {
    const r = n.review;
    return [el("p", {}, tr("La experta decidió: ", "The expert decided: "), el("strong", {}, r.decision === "continue" ? tr("seguir con otra ronda", "another round")
      : r.chosen_iteration ? tr(`confirmar la iteración ${r.chosen_iteration}`, `confirm iteration ${r.chosen_iteration}`) : tr("terminar sin candidata", "finish without a candidate")), `. ${r.summary}`),
    steps(r.next_steps.map((s) => [s.track, s.hypothesis])), steps(r.stopped.map((s) => [`${tr("Descartar", "Drop")} ${s.track}`, s.reason]))];
  }
  return [el("p", {}, tr("Este es el plan. Los detalles están más abajo:", "This is the plan. The details are below:")), steps(n.plan)];
}

function approvalBox(n) {
  const send = async (answer) => {
    for (const button of box.querySelectorAll("button")) button.disabled = true;
    refusals.delete(n.id);
    try {
      const response = await fetch(`/api/approve/${n.id}`, {
        method: "POST", signal: AbortSignal.timeout(20000), body: JSON.stringify({ seen: n.answer.seen, ...answer }),
        headers: { "Content-Type": "application/json", "X-ADSL-Key": localStorage.getItem(KEY) || "" } });
      if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || `HTTP ${response.status}`);
      drafts.delete(n.id);
    } catch (error) {
      refusals.set(n.id, `${error.message} `); // the new text makes the box appear again
    }
    await poll();
    render();
  };
  if (n.answer.queued) {
    return el("div", { class: "notice info" }, el("p", {}, tr("Tu respuesta está en la cola.", "Your answer is in the queue.")),
      !n.answer.worker && idleWorker());
  }
  const canRedirect = n.tracks > 0 || n.stage === "library";
  const note = el("textarea", { rows: "2", maxlength: "2000", "data-focus": "note", "aria-label": tr("Cambios que pides", "Changes you want"),
    placeholder: tr("Si quieres cambios, escríbelos aquí", "If you want changes, write them here") });
  note.value = drafts.get(n.id) || "";
  const press = (text, kind, action) => {
    const button = el("button", { type: "button", class: kind, "data-focus": kind + text }, text);
    button.addEventListener("click", action);
    return button;
  };
  const change = press(tr("Pedir cambios", "Ask for changes"), "plain", () => send({ note: note.value.trim() }));
  const approve = press(tr("Aprobar", "Approve"), "main", () => send({}));
  const refresh = () => {
    const written = note.value.trim() !== "";
    change.disabled = !written;
    approve.disabled = canRedirect && written; // or the note would be lost without a word
  };
  note.addEventListener("input", () => { drafts.set(n.id, note.value); refresh(); });
  refresh();
  const box = el("div", { class: "notice warning approval" }, el("h3", {}, tr("Espera tu aprobación", "Waiting for your approval")), proposal(n),
    canRedirect && note,
    el("div", { class: "row" }, approve, canRedirect && change,
      n.stage === "library" && press(tr("Seguir sin papers", "Continue without papers"), "plain", () => send({ papers: false }))),
    n.answer.refusal && el("p", { role: "alert" }, el("strong", {}, tr("No se pudo: ", "Not done: ")), n.answer.refusal),
    !n.answer.worker && idleWorker());
  return box;
}

const idleWorker = () => el("p", { class: "muted" }, tr("Nadie está atendiendo la cola. Para que avance, deja corriendo ", "Nobody is working through the queue. To move on, keep this running: "),
  el("code", {}, "adsl work --watch"));

/** Null when this page may not approve: then it shows the command. */
function answerState(d) {
  const s = d.state;
  if (s.status !== "awaiting_approval" || !latest.approvals || !localStorage.getItem(KEY)) return null;
  return { seen: s.updated, worker: latest.worker, refusal: refusals.get(s.id) || "",
    queued: latest.queue.some((r) => r.kind === "approve" && r.investigation_id === s.id && ["pending", "running"].includes(r.status)) };
}

function notice(n) {
  const box = el("div", { class: "notices" });
  if (n.holdout && n.holdout.experiments > 1) {
    box.append(el("p", { class: "notice warning" },
      `This holdout has been measured by ${n.holdout.experiments} experiments in `
      + `${n.holdout.investigations} investigations. Picking the best of them makes it optimistic.`));
  }
  if (n.status === "awaiting_approval") {
    box.append(n.answer ? approvalBox(n) : approvalCommand(n));
  }
  if (n.status === "running") {
    box.append(el("p", { class: "notice info" },
      `Running: ${STAGE_NAMES[n.stage]}. State last saved `, since(n.updated),
      `. A job saves nothing until it ends (limit ${duration(n.timeout)}). If no run is active, `,
      el("code", {}, "adsl status"), " marks this one as interrupted."));
  }
  if (n.errors.length) {
    box.append(el("div", { class: "notice critical" },
      el("h3", {}, n.errors.length === 1 ? "1 error" : `${n.errors.length} errors`),
      el("ul", {}, n.errors.map((e) => el("li", {}, e)))));
  }
  return box;
}

function marker(kind, x, y) {
  if (kind === "validation") return svg("circle", { class: `mark ${kind}`, cx: x, cy: y, r: 5 });
  if (kind === "holdout") {
    return svg("path", { class: `mark ${kind}`, d: `M${x} ${y - 6}l6 6-6 6-6-6z` });
  }
  return svg("rect", { class: `mark ${kind}`, x: x - 4, y: y - 4, width: 8, height: 8 });
}

function ticks(low, high) {
  const raw = (high - low) / 5;
  const power = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].find((m) => m * power >= raw) * power;
  const values = [];
  for (let v = Math.ceil(low / step) * step; v <= high; v += step) values.push(v);
  return values;
}

function plot(chart, width) {
  const height = 250;
  const margin = { left: 56, right: 16, top: 20, bottom: 38 };
  const threshold = chart.criterion?.threshold;
  const values = chart.points.flatMap((p) => SERIES.map(([k]) => p[k])).concat(threshold ?? null)
    .filter((v) => v !== null);
  if (!chart.points.some((p) => SERIES.some(([k]) => p[k] !== null))) {
    return el("p", { class: "muted" }, "No measurements yet.",
      chart.criterion && ` Accepted needs ${chart.metric} ${chart.criterion.op} ${num(threshold)}.`);
  }
  let low = Math.min(...values);
  let high = Math.max(...values);
  const pad = (high - low) * 0.08 || Math.abs(high) * 0.1 || 1;
  [low, high] = [low - pad, high + pad];
  const axis = ticks(low, high);
  const band = (width - margin.left - margin.right) / chart.points.length;
  const x = (i) => margin.left + band * (i + 0.5);
  const y = (v) => margin.top + ((high - v) / (high - low)) * (height - margin.top - margin.bottom);
  const offset = { validation: -7, holdout: 7, baseline: 0 };

  const tip = el("div", { class: "tooltip", hidden: "" });
  const root = svg("svg", { width, height, role: "group", "aria-label": `${chart.metric} per iteration` });
  for (const v of axis) {
    root.append(
      svg("line", { class: "grid", x1: margin.left, x2: width - margin.right, y1: y(v), y2: y(v) }),
      svg("text", { class: "tick", x: margin.left - 8, y: y(v) + 4, "text-anchor": "end" }, num(v)));
  }
  if (threshold !== undefined) {
    root.append(
      svg("line", { class: "threshold", x1: margin.left, x2: width - margin.right,
        y1: y(threshold), y2: y(threshold) }),
      svg("text", { class: "tick strong", x: margin.left + 4, y: y(threshold) - 5 },
        `threshold ${chart.criterion.op} ${num(threshold)}`));
  }
  for (const [kind] of SERIES) {
    let path = "";
    const joined = !chart.tracks; // consecutive experiments of parallel tracks are not a sequence
    let pen = "M";
    chart.points.forEach((p, i) => {
      if (p[kind] === null) { pen = "M"; return; }
      path += `${pen}${x(i) + offset[kind]} ${y(p[kind])}`;
      pen = "L";
    });
    if (path && joined) root.append(svg("path", { class: `line ${kind}`, d: path }));
    chart.points.forEach((p, i) => {
      if (p[kind] !== null) root.append(marker(kind, x(i) + offset[kind], y(p[kind])));
    });
  }
  const every = Math.ceil(38 / band);
  chart.points.forEach((p, i) => {
    const measured = SERIES.some(([k]) => p[k] !== null);
    if (i % every === 0) {
      root.append(svg("text", { class: "tick", x: x(i), y: height - 20, "text-anchor": "middle" },
        `#${p.number}`));
      if (!measured) {
        root.append(svg("text", { class: "tick", x: x(i), y: height - 6, "text-anchor": "middle" },
          "no data"));
      }
    }
    const summary = SERIES.map(([k, name]) => `${name} ${num(p[k])}`).join(", ");
    const hit = svg("rect", { class: "hit", x: margin.left + band * i, y: margin.top, width: band,
      height: height - margin.top - margin.bottom, tabindex: "0", "data-focus": `point-${p.number}`,
      "aria-label": `Iteration ${p.number}: ${summary}` });
    const show = () => {
      tip.replaceChildren(...[el("strong", {}, `Iteration ${p.number}`),
        chart.tracks && el("span", {}, chart.tracks[i]),
        ...SERIES.map(([k, name]) => el("span", {}, el("b", {}, num(p[k])), ` ${name.toLowerCase()}`))].filter(Boolean));
      tip.hidden = false;
      tip.style.left = `${Math.min(x(i) + 16, width - 150)}px`;
    };
    const hide = () => { tip.hidden = true; };
    hit.addEventListener("pointerenter", show);
    hit.addEventListener("pointerleave", hide);
    hit.addEventListener("focus", show);
    hit.addEventListener("blur", hide);
    root.append(hit);
  });
  return el("div", { class: "plot" }, root, tip);
}

function chartPanel({ chart, width }) {
  const legend = el("ul", { class: "legend" },
    SERIES.map(([kind, name]) => el("li", {},
      svg("svg", { width: 14, height: 14, "aria-hidden": "true" }, marker(kind, 7, 7)), name)),
    el("li", {}, svg("svg", { width: 18, height: 14, "aria-hidden": "true" },
      svg("line", { class: "threshold", x1: 0, x2: 18, y1: 7, y2: 7 })), "Threshold"));
  const open = openState.get("values") ?? false;
  const values = el("details", { class: "values", open: open ? "" : null },
    el("summary", { "data-focus": "values" }, "Values as a table"),
    table(["Iteration", ...SERIES.map(([, name]) => name)],
      chart.points.map((p) => [`#${p.number}`, ...SERIES.map(([k]) => num(p[k]))]), "numbers"));
  values.addEventListener("toggle", () => openState.set("values", values.open));
  return panel(`${chart.metric} per iteration`, legend, plot(chart, width), values);
}

function metricTable(metrics) {
  const rows = new Map();
  for (const [name, value] of Object.entries(metrics)) {
    const [, prefix, base] = name.match(/^(?:(holdout_baseline|baseline|holdout|train)_)?(.*)$/);
    if (!rows.has(base)) rows.set(base, {});
    rows.get(base)[prefix || "validation"] = value;
  }
  const trained = [...rows.values()].some((row) => row.train !== undefined);
  const columns = trained ? [["train", "Training"], ...SERIES] : [...SERIES];
  if ([...rows.values()].some((row) => row.holdout_baseline !== undefined)) {
    columns.push(["holdout_baseline", "Holdout baseline"]);
  }
  return table(["Metric", ...columns.map(([, name]) => name)],
    [...rows].map(([base, row]) => [base, ...columns.map(([k]) => num(row[k]))]), "numbers");
}

function diagnostics(found) {
  const largest = Math.max(...found.importance.map((i) => i.importance), 1e-9);
  return [
    found.warnings.length > 0 && el("div", { class: "notice warning" },
      el("h5", {}, "Check before trusting this"),
      el("ul", {}, found.warnings.map((w) => el("li", {}, w)))),
    found.importance.length > 0 && [el("h5", {}, "What the model relies on (fall in r2 when shuffled)"),
      el("ul", { class: "importance" }, found.importance.slice(0, 8).map((i) => el("li", {},
        el("span", {}, i.feature),
        svg("svg", { class: "bar info", "aria-hidden": "true" },
          svg("rect", { class: "fill", height: "6", rx: "3",
            width: `${Math.max(0, i.importance / largest) * 100}%` })),
        el("span", {}, num(i.importance)))))],
  ];
}

function comparison(runs) {
  const groups = new Map();
  for (const run of runs) {
    const key = `${run.target} · ${run.metric} · data ${run.dataset || "unknown"}`;
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(run);
  }
  const root = el("div", { class: "primary" },
    el("header", {}, el("h2", {}, "Compare runs"),
      el("p", { class: "muted" }, "Best experiment of each investigation, ordered by validation. "
        + "Runs are only comparable inside one group: same target and same data files.")),
    runs.length === 0 && el("p", { class: "muted" }, "No finished experiments yet."));
  for (const [title, rows] of groups) {
    rows.sort((a, b) => (a.higher ? b.validation - a.validation : a.validation - b.validation));
    root.append(panel(title,
      el("p", { class: "muted" }, `Holdout measured by ${rows[0].looks} experiments.`),
      table(["Run", "Status", "Model", "Tries", "Validation", "Holdout", "Baseline"], rows.map((r) => [
        el("a", { href: `#${r.id}`, "data-focus": `compare-${r.id}` }, r.title), badge(r.status),
        r.model ? label(r.model) : "–", String(r.iterations), num(r.validation), num(r.holdout),
        num(r.baseline)]))));
  }
  return root;
}

function targetPlot(r) {
  const width = 900;
  const height = 220;
  const margin = { left: 56, right: 8, top: 8, bottom: 20 };
  const points = r.series;
  const values = points.flatMap((p) => [p.low, p.high]).filter((v) => v !== null);
  if (values.length === 0) return el("p", { class: "muted" }, "The target has no values.");
  let [low, high] = [Math.min(...values), Math.max(...values)];
  if (low === high) [low, high] = [low - 1, high + 1];
  const x = (i) => margin.left + (i / Math.max(points.length - 1, 1)) * (width - margin.left - margin.right);
  const y = (v) => margin.top + ((high - v) / (high - low)) * (height - margin.top - margin.bottom);
  const root = svg("svg", { viewBox: `0 0 ${width} ${height}`, width: "100%", role: "img",
    "aria-label": `${r.target} over time, from ${r.start} to ${r.end}` });
  for (const v of ticks(low, high)) {
    root.append(svg("line", { class: "grid", x1: margin.left, x2: width - margin.right, y1: y(v), y2: y(v) }),
      svg("text", { class: "tick", x: margin.left - 8, y: y(v) + 4, "text-anchor": "end" }, num(v)));
  }
  let line = "";
  let range = "";
  let pen = "M";
  points.forEach((p, i) => {
    if (p.mean === null) { pen = "M"; return; }
    line += `${pen}${x(i)} ${y(p.mean)}`;
    range += `M${x(i)} ${y(p.low)}V${y(p.high)}`;
    pen = "L";
  });
  root.append(svg("path", { class: "range", d: range }), svg("path", { class: "line validation", d: line }));
  for (const [split, name] of [[r.splits[0], "validation"], [r.splits[1], "holdout"]]) {
    const index = points.findIndex((p) => p.at >= split);
    if (index < 0) continue;
    root.append(svg("line", { class: "threshold", x1: x(index), x2: x(index), y1: margin.top,
      y2: height - margin.bottom }),
      svg("text", { class: "tick strong", x: x(index) + 4, y: margin.top + 10 }, name));
  }
  root.append(svg("text", { class: "tick", x: margin.left, y: height - 4 }, r.start),
    svg("text", { class: "tick", x: width - margin.right, y: height - 4, "text-anchor": "end" }, r.end));
  return el("div", { class: "plot" }, root);
}

function explorationList(found) {
  return el("div", { class: "primary" },
    el("header", {}, el("h2", {}, "Data exploration")),
    found.length === 0 ? panel("Nothing explored yet", el("p", {}, "Run this in the ADSL home:"),
      el("code", { class: "command" },
        "adsl eda --dataset <part.parquet> --target <column> --time-column <column>"))
      : panel("Explorations", table(["Target", "Made", "Rows", "From", "To"], found.map((e) => [
        el("a", { href: `#eda/${e.id}`, "data-focus": `eda-${e.id}` }, e.target), moment(e.created),
        String(e.rows), e.start, e.end]))));
}

function exploration(r) {
  const minutes = r.step_seconds / 60;
  const exclude = `exclude: [${r.exclude.map((e) => `'${e.name.replaceAll("'", "''")}'`).join(", ")}]`;
  return el("div", { class: "primary" },
    el("header", {}, el("h2", {}, `Exploration of ${r.target}`),
      el("p", { class: "muted" }, `${r.rows} rows, ${r.columns_total} numeric columns, one every `
        + `${num(minutes)} min. Correlation with its own previous value: `
        + `${num(r.previous_value_correlation)}.`)),
    r.warnings.length > 0 && el("div", { class: "notice warning" },
      el("ul", {}, r.warnings.map((w) => el("li", {}, w)))),
    panel("Target over time", el("p", { class: "muted" },
      "Line: mean; shade: minimum to maximum. A break is a stretch without data."), targetPlot(r)),
    panel("Signals most related to the target", el("p", { class: "muted" },
      "Training period only. Correlation is not cause."),
      table(["Column", "Same instant", "Best", "Minutes ahead"], r.leads.map((l) =>
        [l.name, num(l.now), num(l.best), num(l.steps_ahead * minutes)]), "numbers")),
    panel("Changes between periods", el("p", { class: "muted" },
      "Shift: holdout mean minus training mean, in standard deviations. Above 1, look closer."),
      table(["Column", "Train", "Validation", "Holdout", "Shift"], r.drift.map((d) =>
        [d.name, num(d.train), num(d.validation), num(d.holdout), num(d.shift)]), "numbers")),
    r.exclude.length > 0 && panel("Suggested exclusions (possible leakage)",
      table(["Column", "Why"], r.exclude.map((e) => [e.name, e.reason])),
      el("p", { class: "muted" }, "Review them, then paste into the design parameters:"),
      el("code", { class: "command", tabindex: "0", "data-focus": "exclude" }, exclude)),
    r.unused.length > 0 && collapsible("unused", `Columns that add little (${r.unused.length})`,
      table(["Column", "Why"], r.unused.map((e) => [e.name, e.reason]))),
    collapsible("columns", `All columns (${r.columns.length})`,
      table(["Column", "Empty %", "Min", "Median", "Max", "Distinct", "Unchanged since"], r.columns.map((c) =>
        [c.name, num(Math.round(c.missing * 1000) / 10), num(c.minimum), num(c.median), num(c.maximum),
          String(c.distinct), c.frozen_since || "–"]), "numbers")));
}

function card({ item: it, status }) {
  const { result, evaluation } = it;
  const open = ["running", "awaiting_approval"].includes(status);
  const changed = (name) => Object.hasOwn(it.changed, name);
  return el("article", { class: "panel iteration" },
    el("div", { class: "row spread" },
      el("h4", {}, it.final ? `Final measurement: ${it.variant || it.track}`
        : it.track ? `Round ${it.round}, ${it.track} (iteration ${it.number})`
          : it.variant ? `Iteration ${it.number}: ${it.variant}` : `Iteration ${it.number}`),
      evaluation ? badge(evaluation.decision)
        : el("span", { class: "muted" }, result ? "not evaluated" : open ? "not executed yet"
          : "not executed")),
    el("p", { class: "hypothesis" }, it.hypothesis),
    it.rationale && el("p", { class: "muted" }, it.rationale),
    el("h5", {}, `Parameters for ${it.job_type}`),
    el("dl", { class: "params" }, Object.entries(it.parameters).map(([name, value]) =>
      el("div", { class: changed(name) ? "changed" : null },
        el("dt", {}, name),
        el("dd", {}, value === null ? "none" : paramText(name, value),
          changed(name) && el("span", { class: "was" }, ` was ${it.changed[name] === null ? "none" : paramText(name, it.changed[name])}`))))),
    result && result.status !== "succeeded" && el("p", { class: "notice critical" },
      `Experiment ${result.status} (${label(result.error_kind || "unknown")}): ${result.error || ""}`),
    result && Object.keys(result.metrics).length > 0 && [el("h5", {}, "Measured"),
      metricTable(result.metrics)],
    it.diagnostics && diagnostics(it.diagnostics),
    evaluation && [el("h5", {}, "Checks"),
      el("ul", { class: "checks" }, Object.entries(evaluation.checks).map(([name, ok]) =>
        el("li", { class: ok ? "pass" : "fail" },
          el("span", { class: "glyph", "aria-hidden": "true" }, ok ? "✓" : "✕"),
          `${ok ? "Passed" : "Failed"}: ${name}`))),
      el("p", {}, evaluation.rationale)],
    result && el("p", { class: "muted facts" },
      el("span", {}, `Duration ${result.duration_seconds.toFixed(1)} s`),
      el("span", {}, `Peak memory ${Math.round(result.peak_memory_mb)} MB`),
      result.summary && el("span", {}, result.summary)));
}

function leaderboard({ metric, rows, winner }) {
  const ran = rows.filter((r) => r.decision).length;
  return panel(`Variants by validation ${metric}`,
    el("p", { class: "muted" }, `${ran} of ${rows.length} run. The best one is chosen on validation data; `
      + "only it is measured on the holdout."),
    table(["Variant", `Validation ${metric}`, "Result", "Warnings", "Iteration"], rows.map((r) => [
      r.name === winner ? el("strong", {}, `${r.name} (chosen)`) : r.name, num(r.value),
      r.decision ? badge(r.decision) : "not run yet", String(r.warnings),
      r.number === null ? "–" : String(r.number)]), "numbers"));
}

/** A sweep has too many iterations for a card each: show the final one and the latest. */
function cards(d) {
  const newest = [...d.iterations].reverse();
  return d.sweep ? newest.filter((it, index) => it.final || index === 0) : newest;
}

function review({ critique, note, finished }) {
  if (!critique) {
    return panel("Critic review", el("p", { class: "muted" },
      note || (finished ? "Not performed." : "Not reached yet.")));
  }
  const groups = ["blocking", "minor"].map((severity) => {
    const found = critique.concerns.filter((c) => c.severity === severity);
    return found.length > 0 && el("div", {},
      el("h4", { class: `severity ${severity}` },
        `${severity === "blocking" ? "✕ Blocking" : "· Minor"} (${found.length})`),
      el("ul", {}, found.map((c) => el("li", {}, el("strong", {}, `${label(c.kind)}: `), c.detail))));
  });
  return panel("Critic review", el("p", {}, critique.summary),
    critique.concerns.length ? groups : el("p", { class: "muted" }, "No concerns."),
    critique.next_steps.length > 0 && [el("h4", {}, "Next steps"),
      el("ul", {}, critique.next_steps.map((s) => el("li", {}, s)))]);
}

function triagePanel(t) {
  const list = (title, items) => items.length > 0 &&
    [el("h4", {}, title), el("ul", {}, items.map((i) => el("li", {}, i)))];
  return panel("Triage",
    el("p", {}, `${label(t.category)}, confidence ${num(t.confidence)}. ${t.analysis_type}`),
    list("Missing information", t.missing_information), list("Risks", t.risks));
}

function libraryPanel(l) {
  const title = new Map(l.papers.map((p) => [p.id, p.title]));
  const list = (name, items) => items.length > 0 && [el("h4", {}, name), el("ul", {}, items.map((f) =>
    el("li", {}, f.text, el("span", { class: "muted" }, ` (${f.papers.map((id) => title.get(id)).join("; ")})`))))];
  const known = /^https:\/\/(arxiv\.org|doi\.org|openalex\.org)\//;
  return panel("Theoretical basis",
    l.review ? [el("p", {}, l.review.summary), list("Findings", l.review.findings), list("Beware of", l.review.pitfalls)]
      : el("p", { class: "muted" }, l.searched_at ? "Reading what was found." : "Nothing yet."),
    l.papers.length > 0 && [el("h4", {}, "Papers found"), el("ul", {}, l.papers.map((p) => el("li", {},
      known.test(p.url) ? el("a", { href: p.url, target: "_blank", rel: "noreferrer", "data-focus": p.id }, p.title) : p.title,
      ` ${p.authors}${p.year ? `, ${p.year}` : ""}${l.review && !p.full_text ? " (abstract only)" : ""}`)))],
    el("h4", {}, "Searches"), el("ul", {}, l.queries.map((q) => el("li", {}, q))),
    l.problems.length > 0 && [el("h4", {}, "Problems"), el("ul", {}, l.problems.map((p) => el("li", {}, p)))]);
}

function lessonsPanel({ title, cycle, cycles, outcome, retrospective: r, objections, focus }) {
  const list = (name, items) => items?.length > 0 && [el("h4", {}, name), el("ul", {}, items.map((t) => el("li", {}, t)))];
  return panel(title, el("p", { class: "muted" }, `Cycle ${cycle} of ${cycles}. ${outcome || ""}`),
    el("p", {}, `${r.restart ? "Start again" : "Stop"}: ${r.reason}`), (focus?.focus || r.focus) && el("p", {}, el("strong", {}, "Focus: "), focus?.focus || r.focus),
    list("Objections of the critic", objections || r.objections), list("Learned", r.learned),
    list("Refuted", r.refuted), list("Open questions", r.open_questions), list("Directions", r.next_directions));
}

// What the engine measured before the plan. Older investigations have only part of it.
function profilePanel(p) {
  const some = (rows) => rows?.length > 0;
  const where = (f) => (f.since ? `since ${f.since}` : `${f.series_affected} of ${f.of} series`);
  const gaps = (p.columns || []).filter((c) => c.missing > 0).sort((a, b) => b.missing - a.missing);
  const part = (name, headers, rows) => some(rows) && [el("h4", {}, name), table(headers, rows, "numbers")];
  const percent = (share) => `${num(Number((share * 100).toPrecision(3)))} %`;
  return panel("Exploratory analysis",
    el("p", { class: "muted" }, `${p.rows} rows. Measured on: ${p.measured_on}. No model call.`),
    some(p.warnings) && el("div", { class: "notice warning" }, el("ul", {}, p.warnings.map((w) => el("li", {}, w)))),
    part("Possible leakage", ["Column", "Why"], p.possible_leakage?.map((f) => [f.column, f.reason])),
    part("Frozen signals", ["Column", "Where"], p.frozen_inputs?.map((f) => [f.column, where(f)])),
    part("Outliers", ["Column", "Rows"], p.outliers_in_inputs?.map((f) => [f.column, percent(f.share_of_rows)])),
    part("Signals ahead of the target", ["Column", "Same instant", "Best", "Steps before"],
      p.signals_ahead_of_the_target?.map((f) => [f.column, num(f.same_instant), num(f.best), num(f.steps_before)])),
    part("Missing values", ["Column", "Missing"], gaps.slice(0, 15).map((c) => [c.name, percent(c.missing)])),
    part("Relations with the target", ["Column", "Strength"], p.relations_with_the_target?.slice(0, 10)
      .map((r) => [r.column, num(r.inside_series ?? r.overall ?? r.separation)])));
}

function competitionPanel(c) {
  const p = c.prepared;
  return panel("Competition",
    c.submission ? el("div", { class: "notice" }, el("p", {}, `Submission ready, made with iteration ${c.iteration}. Upload this file yourself:`),
      el("code", { class: "command" }, c.submission))
      : el("p", {}, p && c.iteration ? `Predicting the test rows: ${c.parts_done} of ${p.parts} parts.` : p ? "The search is running; the submission comes after the verdict." : "Preparing the tables."),
    c.problems.length > 0 && el("div", { class: "notice warning" }, el("ul", {}, c.problems.map((t) => el("li", {}, t)))),
    el("p", { class: "muted" }, `Metric: ${c.metric}. Goal: ${c.goal ? `at most ${num(c.goal)}` : "better than always predicting the mean"}.`),
    c.tables.length > 0 && table(["Table", "Part", "Rows"], c.tables.map((t) => [t.name, label(t.role), num(t.rows)])),
    c.joins.length > 0 && [el("h4", {}, "Joins"), table(["Table", "By", "Why"], c.joins.map((j) => [
      j.table_for_test ? `${j.table} / ${j.table_for_test}` : j.table, j.on.join(", "), j.reason]))],
    c.left_out.length > 0 && el("p", { class: "muted" }, `Not joined: ${c.left_out.join("; ")}`),
    p && el("p", { class: "muted" }, `The search uses one of ${p.parts} parts${p.kept_together ? `, with every ${p.kept_together} whole` : ""}. Validation and holdout: ${p.split === "weeks" ? "whole weeks of every season" : "the last rows"}.`
      + (p.left_out_because_test_lacks_them.length ? ` Left out because the test table lacks them: ${p.left_out_because_test_lacks_them.join(", ")}.` : "")));
}

function featuresPanel({ plan: p, problems }) {
  const list = (items) => el("ul", {}, items.map((t) => el("li", {}, t)));
  if (!p) return panel("Feature plan", list(problems));
  const steps = (rows) => table(["Step", "Finding", "Why"], rows.map((s) => [s.label, label(s.finding), s.reason]));
  return panel("Feature plan",
    el("p", { class: "muted" }, "Approved together with the design. Each step runs on the past only and learns from training rows."),
    el("p", {}, p.summary),
    p.exclude.length > 0 && [el("h4", {}, "Excluded, frozen"),
      table(["Column", "Finding", "Why"], p.exclude.map((e) => [e.column, label(e.finding), e.reason]))],
    el("h4", {}, "Common to every track"),
    p.base.length > 0 ? steps(p.base) : el("p", { class: "muted" }, "No steps: the columns as they are."),
    p.variations.map((v) => [el("h4", {}, `Variation: ${v.name}`), el("p", {}, v.hypothesis),
      v.without.length > 0 && el("p", { class: "muted" }, `Leaves out: ${v.without.map((n) => p.base[n - 1]?.label).join("; ")}`),
      v.add.length > 0 && steps(v.add)]),
    p.risks.length > 0 && [el("h4", {}, "Risks"), list(p.risks)]);
}

const stepText = (s) => `${s.op}${s.rows ? ` ${s.rows}` : ""}${s.by ? ` by ${s.by}` : ""}${s.how ? ` with ${s.how}` : ""}: ${s.columns.join(", ")}`;
const paramText = (name, value) => (name === "steps" && Array.isArray(value) && value.length > 0
  ? value.map(stepText).join("; ") : num(value));

function explorationPanel(x) {
  const list = (name, items) => items?.length > 0 && [el("h4", {}, name), el("ul", {}, items.map((t) => el("li", {}, t)))];
  const b = x.brief;
  return panel("What the team found in the data",
    b ? [el("p", {}, b.summary), list("Cleaning", b.cleaning), list("Relations", b.relations), list("Features to try", b.features),
      list("Models", b.models), list("Risks", b.risks)]
      : el("p", { class: "muted" }, x.measured ? "The data was measured; the agreement is the feature plan, if there is one." : "Measuring the data."),
    x.analysts.map((a) => el("details", {}, el("summary", { "data-focus": `analyst-${a.name}` }, `${a.name}: ${a.findings.length} findings`),
      el("ul", {}, a.findings.map((f) => el("li", {}, f.text, el("span", { class: "muted" }, ` ${f.evidence}`)))),
      a.questions.length > 0 && el("p", { class: "muted" }, `Asked: ${a.questions.map((q) => q.why || `${q.kind} ${q.column}`).join("; ")}`))),
    x.answers > 0 && el("p", { class: "muted" }, `${x.answers} questions measured for the team.`),
    list("Doubts of the critic", x.doubts), list("Problems", x.problems));
}

function projectPanel({ project, from }) {
  return panel("Project", el("p", {}, el("strong", {}, project), from.length
    ? `. Started from what ${from.length} earlier investigation${from.length === 1 ? "" : "s"} learned:`
    : ". Nothing learned yet when this one started."),
    from.length > 0 && el("ul", {}, from.map((id) =>
      el("li", {}, el("a", { href: `#${id}`, "data-focus": `from-${id}` }, id.slice(0, 8))))));
}

function consultationsPanel(rows) {
  return panel("Help between researchers", rows.map((c) => el("div", { class: "decision" },
    el("h4", {}, `Round ${c.round}: ${c.track} asked ${c.helper}`),
    el("p", { class: "muted" }, `Why: ${c.reason}`),
    c.answer ? [el("p", {}, el("strong", {}, "Asked: "), c.question), el("p", {}, el("strong", {}, "Answer: "), c.answer)]
      : el("p", {}, "No usable answer."))));
}

function talkPanel(notes) {
  const rounds = [...new Set(notes.map((n) => n.round))].reverse();
  return panel("What the researchers told each other", rounds.map((round, k) =>
    el("details", { open: k === 0 }, el("summary", { "data-focus": `talk-${round}` }, `Round ${round}`),
      notes.filter((n) => n.round === round).map((n) => el("div", { class: "decision" },
        el("h4", {}, n.track), el("p", {}, n.finding),
        n.reply && el("p", {}, el("strong", {}, n.to ? `To ${n.to}: ` : "To all: "), n.reply),
        el("p", {}, el("strong", {}, "Lesson: "), n.lesson),
        el("p", {}, el("strong", {}, "Proposes: "), n.proposal),
        n.papers.length > 0 && el("p", { class: "muted" }, `Papers: ${n.papers.join(", ")}`),
        n.search && el("p", { class: "muted" }, `Asks for papers: ${n.search}`))))));
}

function links(l) {
  return panel("Records",
    l.report ? el("p", {}, el("a", { href: `/report/${l.id}`, target: "_blank", rel: "noreferrer",
      "data-focus": "report" }, "Open the technical report"))
      : el("p", { class: "muted" },
        l.finished ? "No report was written for this run." : "The report is written when the run ends."),
    l.url && el("p", {}, el("a", { href: l.url, target: "_blank", rel: "noreferrer",
      "data-focus": "mlflow" }, "Open MLflow")),
    el("p", { class: "muted id" }, `Investigation ${l.id}`),
    l.run && el("p", { class: "muted id" }, `MLflow run ${l.run}`));
}

function callsPanel({ calls, budget }) {
  return collapsible("calls", `Model calls (${calls.length} of ${budget} allowed)`,
    calls.length === 0 ? el("p", { class: "muted" }, "None yet.")
      : table(["Time", "Stage", "Model", "Routing", "Status", "Seconds", "Tokens in", "Tokens out"], calls.map((c) => [
        clock(c.started_at), c.stage, c.reported_model || c.model, c.reason,
        c.error ? `${label(c.status)}: ${c.error}` : label(c.status),
        c.duration_seconds === null ? "–" : c.duration_seconds.toFixed(1),
        ...[c.input_tokens, c.output_tokens].map((n) => n === null ? "–" : count(n)),
      ])));
}

function timeline(events) {
  return collapsible("timeline", "Timeline",
    table(["Time", "Next stage", "Event"],
      events.map((e) => [clock(e.at), STAGE_NAMES[e.stage] || e.stage, e.message])));
}

function emptyState() {
  return el("section", { class: "panel empty" },
    el("h2", {}, "No investigations yet"),
    el("p", {}, "Run one from a terminal in the ADSL home. It appears here by itself."),
    el("code", { class: "command" }, "adsl run-demo --offline"),
    el("p", { class: "muted" }, "Offline runs use canned model replies and real measurements."));
}

function shell() {
  const root = el("div", { class: "investigation" }, el("div", { class: "top" }),
    el("div", { class: "columns" }, el("div", { class: "primary" }), el("div", { class: "side" })));
  root.dataset.key = "shell";
  return root;
}

const missing = () => el("section", { class: "panel empty" },
  el("p", {}, "Nothing to show for this investigation. Pick one from the list."));

function renderDetail(d) {
  const host = $("detail");
  if (d?.live) {
    renderLive(host, d);
    return;
  }
  if (d?.explorations || d?.series) {
    document.title = "Data exploration · ADSL";
    sync(host, [d.series ? { key: `eda-${d.created}`, data: d, build: exploration }
      : { key: "eda-list", data: d.explorations, build: explorationList }]);
    return;
  }
  if (d?.by) {
    document.title = "Token usage · ADSL";
    sync(host, [{ key: "tokens", data: d, build: tokenUsage }]);
    return;
  }
  if (d?.runs) {
    document.title = "Compare runs · ADSL";
    sync(host, [{ key: "compare", data: d.runs, build: comparison }]);
    return;
  }
  if (!d) {
    const build = latest.list.length === 0 ? emptyState : missing;
    sync(host, [{ key: build === missing ? "missing" : "empty", data: 0, build }]);
    return;
  }
  const s = d.state;
  if (host.firstElementChild?.dataset.id !== s.id) {
    const root = shell();
    root.dataset.id = s.id;
    host.replaceChildren(root);
    document.title = `${s.title} · ADSL`;
  }
  const [top, columns] = host.firstElementChild.children;
  const [primary, side] = columns.children;
  const finished = !["running", "awaiting_approval"].includes(s.status);
  const item = (key, data, build) => ({ key, data, build });

  sync(top, [
    item("header", { title: s.title, objective: s.objective, status: s.status, offline: s.offline,
      verdict: s.verdict, reason: s.reason, profile: s.profile, mode: s.mode, created: s.created,
      updated: s.updated }, header),
    item("pipeline", { stages: d.stages, iteration: s.iteration, max: s.max_iterations,
      status: s.status, tracks: s.tracks }, pipeline),
    item("notice", { holdout: d.holdout, id: s.id, status: s.status, stage: s.stage, offline: s.offline,
      errors: s.errors, tracks: s.tracks, queries: s.library?.queries || [],
      answer: answerState(d), review: s.status === "awaiting_approval" ? d.reviews.at(-1)?.review : null,
      plan: s.status === "awaiting_approval" ? d.iterations.filter((i) => !i.result).map((i) => [i.track || "", i.hypothesis]) : [],
      updated: s.status === "running" ? s.updated : null, timeout: d.job_timeout_seconds }, notice),
  ]);
  const width = Math.max(320, Math.floor(primary.clientWidth) - 34);
  sync(primary, [
    d.chart && item("chart", { chart: d.chart, width }, chartPanel),
    d.reviews.length > 0 && item("reviews", { reviews: d.reviews, tracks: d.chart.tracks }, reviewsPanel),
    s.competition && item("competition", s.competition, competitionPanel),
    s.features && item("features", s.features, featuresPanel),
    d.talk.length > 0 && item("talk", d.talk, talkPanel),
    d.consultations.length > 0 && item("consultations", d.consultations, consultationsPanel),
    d.sweep && item("sweep", d.sweep, leaderboard),
    ...cards(d).map((it) =>
      item(`iteration-${it.number}`, { item: it, status: s.status }, card)),
    item("calls", { calls: d.calls, budget: s.call_budget }, callsPanel),
    item("timeline", d.events, timeline),
  ]);
  sync(side, [
    item("review", { critique: s.critique, note: s.critic_note, finished }, review),
    s.triage && item("triage", s.triage, triagePanel),
    s.inherited?.retrospective && item("inherited", { cycle: s.cycle, cycles: s.cycles, title: "What this cycle started from", ...s.inherited }, lessonsPanel),
    s.retrospective && item("retrospective", { cycle: s.cycle, cycles: s.cycles, title: "What the next cycle takes", retrospective: s.retrospective }, lessonsPanel),
    s.exploration?.profile.columns && item("eda", s.exploration.profile, profilePanel),
    s.exploration && (s.exploration.brief || s.exploration.analysts.length > 0 || s.exploration.problems.length > 0)
      && item("exploration", s.exploration, explorationPanel),
    s.library && item("library", s.library, libraryPanel),
    s.project && item("project", { project: s.project, from: s.learned_from }, projectPanel),
    item("links", { id: s.id, finished, report: d.report, url: d.mlflow_url, run: s.mlflow_run_id }, links),
  ]);
}

// Polling -------------------------------------------------------------------

async function get(path) {
  const response = await fetch(path, { signal: AbortSignal.timeout(20000), cache: "no-store" });
  if (response.status === 404) return null;
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error || `HTTP ${response.status}`);
  }
  return response.json();
}

function wantedId() {
  if (location.hash.length > 1) return location.hash.slice(1);
  return "live"; // without an explicit choice, the whole lab
}

async function poll() {
  clearTimeout(timer);
  if (document.hidden || polling) return;
  polling = true;
  let asked = null;
  try {
    const [list, quota, waiting] = await Promise.all(
      [get("/api/investigations"), get("/api/quota"), get("/api/queue")]);
    Object.assign(latest, { list: list.investigations, quota, queue: waiting.queue, approvals: waiting.approvals, worker: waiting.worker });
    inSpanish = list.language === "es";
    $("home").textContent = tr("Laboratorio", "Laboratory");
    selected = asked = wantedId();
    try {
      const path = asked === "live" ? "/api/live"
        : asked === "compare" ? "/api/compare"
        : asked === "tokens" ? "/api/tokens"
        : asked === "eda" || asked.startsWith("eda/") ? `/api/${asked}`
          : `/api/investigations/${encodeURIComponent(asked)}`;
      latest.detail = asked ? await get(path) : null;
    } catch (error) {
      // One unreadable investigation must not freeze the list.
      if (latest.detail?.state?.id !== asked) latest.detail = null;
      render();
      throw error;
    }
    lastContact = Date.now();
    problem = "";
    render();
  } catch (error) {
    // TypeError and TimeoutError mean no reply at all; anything else is the server's own message.
    problem = ["TypeError", "TimeoutError", "AbortError"].includes(error.name) ? "lost" : error.message;
    console.warn(error);
  } finally {
    polling = false;
    tick();
    const moved = asked !== null && asked !== wantedId();
    timer = setTimeout(poll, moved && !problem ? 0 : asked === "live" ? LIVE_POLL_MS : POLL_MS);
  }
}

function render() {
  if (!latest.list) return;
  renderList(latest.list);
  renderQueue(latest.queue);
  renderQuota(latest.quota);
  renderDetail(latest.detail);
}

function tick() {
  for (const node of document.querySelectorAll("[data-since]")) node.textContent = (node.dataset.es === "" ? agoEs : ago)(node.dataset.since);
  const age = lastContact ? duration((Date.now() - lastContact) / 1000) : null;
  const banner = $("offline-banner");
  banner.hidden = !problem;
  if (problem) {
    const cause = problem === "lost" ? "Connection lost. Is adsl ui still running?" : `Cannot read: ${problem}.`;
    banner.textContent = `${cause} ${age ? `Showing data from ${age} ago.` : ""} Retrying.`;
  }
  $("connection").textContent = document.hidden ? "Paused"
    : problem === "lost" ? "Connection lost" : age ? `Checked ${age} ago` : "Connecting";
}

addEventListener("hashchange", () => { selected = location.hash.slice(1); poll(); });
addEventListener("resize", () => { if (lastContact) render(); }); // not before the first detail arrives
document.addEventListener("visibilitychange", () => { tick(); poll(); });
setInterval(tick, 1000);
poll();
