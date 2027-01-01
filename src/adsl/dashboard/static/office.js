"use strict";

// The lab as an animated office. What people do and say comes from recorded facts: a model call under way,
// a job running, a result. Walks follow a change in those facts; only what people do while they wait for a
// task (games, music, dancing, coffee) is decoration.
// All art is drawn here. The idea of agents as office characters comes from Pixel Agents, by Pablo De Lucca.

/** Texts come in pairs, [Spanish, English]; the lab's settings choose. */
let inSpanish = true;
const tr = (es, en) => (inSpanish ? es : en);

const Office = (() => {
  const W = 1280;
  const H = 680;
  const K = 1.3; // size of people and furniture
  const WALL = 190;
  const AISLE = 372;
  const SPEED = 230; // units per second
  const DESKS = { triage: [96, 300], planner: [96, 500], librarian: [822, 300], expert: [1184, 300], critic: [1184, 500] };
  const BENCHES = [[290, 300], [470, 300], [650, 300], [290, 500], [470, 500], [650, 500]];
  const DOOR = [812, 658];
  const TABLE = [930, 424];
  const HEAD = [930, 392]; // the expert's place at the table
  const SEATS = [[838, 446], [1022, 446], [930, 500], [824, 386], [1036, 386], [1020, 506]];
  const SPOTS = {
    coffee: [[936, 268], [1002, 272], [1066, 268]],
    dance: [[940, 636], [994, 624], [1046, 640]],
  };
  const INBOX = [752, 654]; // the tray of new requests, next to the door
  const VISIT = { triage: [172, 322], planner: [172, 484], expert: [1106, 322] }; // beside their desks
  const SHELF = [196, 226]; // in front of the books
  // Where experiments are recorded, only if a local MLflow server answers. The columns run between desks.
  const RECORDS = { few: [[380, 652], [470, 652], [560, 652]], many: [[380, 652], [560, 652], [420, 652], [520, 652], [400, 664], [540, 664]] };
  const REST = {
    wait: ["esperando tarea", "waiting for a task"], game: ["jugando un rato", "playing a game"],
    music: ["escuchando música", "listening to music"], dance: ["bailando", "dancing"],
    coffee: ["tomando café", "having coffee"],
  };
  const SHIRT = ["#3f7fd1", "#2f9d6a", "#c9553f", "#8a5cc2", "#c98a1e", "#2a9aa8"];
  // How each person looks. Women and men alternate, so that the lab stays balanced with any number of tracks.
  const LOOKS = {
    triage: { hair: "#8a4b2a", skin: "#f0c8a0", style: "long", headset: true },
    planner: { hair: "#20232a", skin: "#e3b38a", style: "short", beard: true },
    librarian: { hair: "#7a2f1d", skin: "#f0c8a0", style: "bob", glasses: true },
    expert: { hair: "#c3c8cf", skin: "#c98f64", style: "bun", glasses: true },
    critic: { hair: "#3b2a20", skin: "#8d5a3b", style: "short", glasses: true },
    you: { hair: "#6b4a2f", skin: "#e3b38a", style: "short" },
  };
  const TEAM = [
    { hair: "#3b2a20", skin: "#8d5a3b", style: "short", beard: true },
    { hair: "#20232a", skin: "#e3b38a", style: "ponytail" },
    { hair: "#a8742c", skin: "#f0c8a0", style: "short" },
    { hair: "#b5542f", skin: "#f0c8a0", style: "bob", glasses: true },
    { hair: "#6b6f77", skin: "#c98f64", style: "short", glasses: true },
    { hair: "#20232a", skin: "#8d5a3b", style: "long" },
  ];
  const CLOTHES = { expert: "#2b2f3a", critic: "#7b2f3f", triage: "#4c7a5a", planner: "#365f91", librarian: "#7a5a9e", you: "#e0a526" };
  const THINKING = {
    triage: ["leyendo", "reading"], planner: ["planificando", "planning"],
    librarian: ["buscando papers", "searching papers"],
    scientist: ["estudiando los datos", "studying the data"],
    expert: ["decidiendo", "deciding"], critic: ["revisando", "reviewing"],
  };
  const COLORS = {
    thinking: "#ffffff", working: "#c8f2e6", waiting: "#ffc93c", failed: "#f6a5a0", done: "#bdebc5",
    stopped: "#d3d7dc", queued: "#e3e8ed", idle: "#eceff2",
  };
  const INK = "#22252b";
  const ENDED = ["done", "failed"];

  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const dark = matchMedia("(prefers-color-scheme: dark)");
  const canvas = document.createElement("canvas");
  canvas.className = "office";
  canvas.setAttribute("aria-hidden", "true"); // the list below the drawing says the same in words
  const g = canvas.getContext("2d");
  const crew = new Map();
  let scene = { board: [], pending: 0, title: "", mlflow: false, logged: 0 }; // board: the columns of a kanban
  let meeting = false;
  let last = 0;
  let running = false;
  let cards = []; // where the cards of the board are, to open them
  let scale = 1;

  const hash = (text) => [...text].reduce((sum, c) => (sum * 31 + c.charCodeAt(0)) >>> 0, 7);
  const same = (a, b) => a && b && a[0] === b[0] && a[1] === b[1];

  // Behaviour ------------------------------------------------------------------

  /** Free to rest: nothing assigned, or finished a while ago and nobody is discussing the result. */
  function resting(p) {
    if (p.role === "you" || (meeting && p.role === "scientist" && p.doing !== "idle")) return false;
    return p.doing === "idle" || (["done", "stopped"].includes(p.doing) && p.clock - p.changed > 8);
  }

  /** Where someone belongs, given what they are doing. */
  function place(p) {
    if (p.role === "you") return DOOR;
    if (p.spot && resting(p)) return p.spot;
    if (p.role === "scientist") {
      return meeting && ENDED.includes(p.doing) ? SEATS[p.bench % SEATS.length] : BENCHES[p.bench % BENCHES.length];
    }
    return meeting && p.role === "expert" ? HEAD : DESKS[p.role];
  }

  /** To the aisle, along it, then to the spot: this keeps people out of the furniture. */
  function route(p, [x, y]) {
    if (Math.abs(p.x - x) < 1) return Math.abs(p.y - y) < 1 ? [] : [[x, y]];
    const lane = AISLE + (p.index % 5) * 5; // so that people who cross do not merge
    return [[p.x, lane], [x, lane], [x, y]];
  }

  /** Handovers. Each one follows a recorded change: a call that started, a task given, a result. */
  function errands(old, p) {
    const fetch = (at, ask) => [{ at, say: ask, wait: 0.8 }, { at: place(p), say: tr("¡lo tengo!", "got it!"), wait: 0, paper: true }];
    if (p.doing === "thinking" && old.doing !== "thinking") {
      if (p.role === "triage") return fetch(INBOX, tr("¡nueva solicitud!", "a new request!"));
      if (p.role === "planner") return fetch(VISIT.triage, tr("¿qué necesitan?", "what do they need?"));
      if (p.role === "librarian") return fetch(SHELF, tr("¿qué se ha publicado?", "what has been published?"));
      if (p.role === "critic") return fetch(VISIT.expert, tr("¿y los resultados?", "show me the results"));
    }
    if (p.role !== "scientist" || !p.task) return [];
    const team = [...crew.values()].filter((q) => q.role === "scientist");
    const spots = team.length > 3 ? RECORDS.many : RECORDS.few;
    const recorded = scene.mlflow && p.tracked && !(old.tracked && p.task === old.task)
      ? [{ at: spots[p.bench % spots.length], say: tr("registro en MLflow", "recording in MLflow"), wait: 2, paper: true }] : [];
    const other = p.helper && old.helper !== p.helper && team.find((q) => q.track === p.helper);
    if (other) { // a visit to the colleague's desk
      const [x, y] = BENCHES[other.bench % BENCHES.length];
      return [...recorded, { at: [x + 86, y + 14], say: tr("¿me ayudas con esto?", "can you help me?"), wait: 3 },
        { at: place(p), say: tr("¡gracias!", "thank you!"), wait: 0, paper: true }];
    }
    if (p.task !== old.task && p.helper) return recorded; // the next try came out of that visit
    if (p.task !== old.task && !ENDED.includes(p.doing)) {
      return p.final || p.round > 1 ? fetch(VISIT.expert, tr("¿qué sigue?", "what next?")) : fetch(VISIT.planner, tr("¿tarea para mí?", "any task for me?"));
    }
    // With MLflow, first the record and then the results; it is written a moment after the experiment ends.
    if (recorded.length || (!scene.mlflow && ENDED.includes(p.doing) && !ENDED.includes(old.doing))) {
      return [...recorded, { at: VISIT.expert, say: tr("mis resultados", "my results"), wait: 0.8, paper: true }];
    }
    return [];
  }

  function update(people, next) {
    const fresh = crew.size === 0;
    scene = next;
    meeting = people.some((p) => (p.role === "expert" && p.doing === "thinking")
      || (p.role === "you" && /expert/.test(p.says || "")));
    let bench = 0;
    people.forEach((facts, index) => {
      const old = crew.get(facts.id);
      const before = old?.facts;
      const p = { ...old, ...facts, facts, index, bench: facts.role === "scientist" ? bench++ : index };
      if (!old) Object.assign(p, { path: [], stops: [], stop: null, rest: "wait", spot: null, changed: -9, clock: hash(facts.id) % 90 });
      // Keys that the new facts lack belong to an earlier task.
      if (before) for (const key of Object.keys(before)) if (!(key in facts)) delete p[key];
      if (before && (before.doing !== p.doing || before.task !== p.task)) {
        Object.assign(p, { changed: p.clock, until: p.clock + 14, rest: "wait", spot: null });
      }
      const goal = place(p);
      if (!old) [p.x, p.y] = fresh || calm.matches ? goal : DOOR;
      crew.set(facts.id, p);
      send(p, goal, before && !calm.matches ? errands(before, p) : []);
    });
    const present = new Set(people.map((p) => p.id));
    for (const key of [...crew.keys()]) if (!present.has(key)) crew.delete(key);
    start();
  }

  function send(p, goal, first = []) {
    if (same(p.goal, goal) && !first.length) return;
    p.goal = goal;
    if (calm.matches) {
      Object.assign(p, { x: goal[0], y: goal[1], path: [], stops: [], stop: null });
      return;
    }
    const kept = first.length ? [] : p.stops.filter((s) => s.say);
    p.stops = [...kept, ...first, { at: goal, wait: 0 }];
    if (!p.stop?.say) advance(p); // otherwise finish the errand under way first
  }

  function advance(p) {
    p.stop = p.stops.shift() || null;
    if (!p.stop) return;
    p.path = route(p, p.stop.at);
    p.pause = p.stop.wait;
  }

  function move(p, seconds) {
    p.clock += seconds;
    let left = SPEED * seconds;
    while (p.path.length && left > 0) {
      const [x, y] = p.path[0];
      const distance = Math.hypot(x - p.x, y - p.y);
      const share = Math.min(1, left / (distance || 1));
      p.x += (x - p.x) * share;
      p.y += (y - p.y) * share;
      left -= distance;
      if (share === 1) p.path.shift();
    }
    if (!p.path.length && p.stop) {
      p.pause -= seconds;
      if (p.pause <= 0) advance(p);
    }
    if (!p.stop && resting(p) && p.clock > (p.until || 0)) relax(p);
  }

  /** Something else to do while waiting. Places are for one person each. */
  function relax(p) {
    const free = (place_) => SPOTS[place_].find((s) => ![...crew.values()].some((o) => o !== p && same(o.spot, s)));
    const choices = ["wait", "game", "music", "game", "dance", "coffee"].filter((c) => c !== p.rest);
    p.rest = choices[Math.floor(Math.random() * choices.length)];
    p.spot = SPOTS[p.rest] ? free(p.rest) || null : null;
    if (SPOTS[p.rest] && !p.spot) p.rest = "game";
    p.until = p.clock + 9 + Math.random() * 12;
    send(p, place(p));
  }

  // Pets -----------------------------------------------------------------------

  const PETS = [
    { kind: "cat", x: 1000, y: 512, speed: 42, rests: ["sit", "sleep", "sleep"] },
    { kind: "hedgehog", x: 200, y: 566, speed: 16, rests: ["sit", "curl"] },
    { kind: "mouse", x: 560, y: 580, speed: 120, rests: ["sit"] },
  ].map((pet, i) => ({ ...pet, path: [], rest: pet.rests.at(-1), until: 4 + i * 3, clock: i * 5, left: false }));

  /** They wander along the aisle and the front of the room, and cross between two rows of desks. */
  function wander(pet, seconds) {
    pet.clock += seconds;
    if (pet.path.length) {
      const [x, y] = pet.path[0];
      const distance = Math.hypot(x - pet.x, y - pet.y);
      const share = Math.min(1, (pet.speed * seconds) / (distance || 1));
      if (Math.abs(x - pet.x) > 1) pet.left = x < pet.x;
      pet.x += (x - pet.x) * share;
      pet.y += (y - pet.y) * share;
      if (share === 1) pet.path.shift();
      if (!pet.path.length) {
        pet.rest = pet.rests[Math.floor(Math.random() * pet.rests.length)];
        pet.until = pet.clock + (pet.rest === "sit" ? 3 : 9) + Math.random() * 6;
      }
    } else if (pet.clock > pet.until) {
      const front = Math.random() < 0.5;
      const y = front ? 556 + Math.random() * 34 : 344 + Math.random() * 14;
      const x = front ? 50 + Math.random() * 650 : 60 + Math.random() * 720;
      pet.path = (pet.y > 450) === front ? [[x, y]] : [[380, pet.y], [380, y], [x, y]];
    }
  }

  function drawPet(pet) {
    const walking = pet.path.length > 0;
    const step = walking ? Math.floor(pet.clock * (pet.kind === "hedgehog" ? 5 : 9)) % 2 : 0;
    if (pet.left) g.scale(-1, 1);
    box("rgb(0 0 0 / 0.16)", -10, -2, 20, 3);
    if (pet.kind === "cat") { // a tuxedo cat: black, with white chest, muzzle and paws
      const [fur, sheen, white] = ["#1f2229", "#3b404b", "#ffffff"];
      if (!walking && pet.rest === "sleep") {
        const breath = Math.floor(pet.clock * 1.2) % 2;
        box(fur, -11, -8 - breath, 20, 8 + breath);
        box(sheen, -8, -8 - breath, 12, 1);
        box(fur, 4, -9, 10, 8);
        box(fur, 5, -11, 3, 3);
        box(fur, 10, -11, 3, 3);
        box(white, 9, -4, 5, 3);
        box("#8b93a0", 10, -6, 3, 1);
        box(sheen, -12, -3, 14, 3);
        box(white, 2, -2, 6, 2);
        const lift = (pet.clock * 0.5) % 1;
        box("#6b7885", 14, -14 - lift * 8, 4, 1);
        box("#6b7885", 16, -13 - lift * 8, 1, 1);
        box("#6b7885", 14, -12 - lift * 8, 4, 1);
        return;
      }
      const wave = Math.floor(pet.clock * 2.5) % 2;
      box(fur, -14, -17 + wave, 3, 11);
      box(fur, -14 + (wave ? -2 : 2), -19 + wave, 3, 4);
      box(fur, -12, -12, 20, 8);
      box(sheen, -10, -12, 15, 1);
      box(white, -7, -5, 11, 1);
      for (const [x, up] of [[-11, step], [-6, 1 - step], [2, step], [6, 1 - step]]) {
        const tall = walking ? 5 - up * 2 : 5;
        box(fur, x, -5, 3, tall);
        box(white, x, -5 + tall - 2, 3, 2);
      }
      box(fur, 5, -19, 11, 10);
      box(fur, 5, -22, 3, 4);
      box(fur, 13, -22, 3, 4);
      box("#f3a9a0", 6, -20, 1, 2);
      box(white, 11, -13, 5, 4);
      box(white, 12, -15, 1, 2);
      box(white, 5, -10, 5, 6);
      box("#c8e05a", 9, -16, 2, 2);
      box("#c8e05a", 14, -16, 2, 2);
      box("#d9546a", 13, -13, 2, 1);
    } else if (pet.kind === "hedgehog") {
      const [spine, tip, face] = ["#6a4a34", "#b89a78", "#e9c9a0"];
      if (!walking && pet.rest === "curl") {
        box(spine, -8, -13, 16, 13);
        box(spine, -10, -10, 20, 8);
        for (let i = 0; i < 9; i++) box(tip, -8 + ((i * 5) % 16), -12 + ((i * 4) % 10), 1, 2);
        return;
      }
      box(face, -6, -4, 15, 4);
      box(spine, -10, -11, 16, 9);
      box(spine, -7, -13, 11, 3);
      for (let i = 0; i < 6; i++) box(tip, -9 + i * 3, -12 + (i % 2) * 4, 1, 3);
      for (let i = 0; i < 5; i++) box(spine, -11 + i * 4, -14 + (i % 2), 1, 3);
      box(face, 5, -8, 6, 6);
      box(face, 10, -5, 3, 3);
      box(INK, 13, -5, 2, 2);
      box(INK, 8, -7, 1, 2);
      box("#8d6748", -5 + step, -2, 3, 2);
      box("#8d6748", 4 - step, -2, 3, 2);
    } else {
      const sniff = !walking && Math.floor(pet.clock * 4) % 2;
      box("#e3a1a1", -15, -3 - step, 9, 1);
      box("#9aa1ab", -7, -7, 12, 6);
      box("#9aa1ab", 3, -8 - sniff, 6, 6);
      box("#c3c8cf", -5, -2, 9, 1);
      box("#e3a1a1", 2, -11 - sniff, 4, 4);
      box(INK, 6, -6 - sniff, 1, 1);
      box("#d9546a", 9, -5 - sniff, 1, 1);
      box("#e3a1a1", -5 + step * 2, -1, 2, 1);
      box("#e3a1a1", 3 - step * 2, -1, 2, 1);
    }
  }

  // Words ----------------------------------------------------------------------

  /** [what they are doing, a detail, the colour of the bubble]. */
  function words(p) {
    if (p.stop?.say) return [p.stop.say, "", "#fff3c4"];
    if (resting(p)) return [tr(...REST[p.rest]), p.result ? `${tr("último", "last")}: ${p.result}` : "", COLORS.idle];
    const color = COLORS[p.doing];
    const track = p.track && p.track !== p.name ? p.track : "";
    const dots = ".".repeat(1 + (Math.floor(p.clock * 2) % 3));
    switch (p.doing) {
      case "thinking": return [tr(...THINKING[p.role]) + dots, scene.title, color];
      case "working": {
        const seconds = Math.max(0, Math.round((Date.now() - Date.parse(p.since)) / 1000));
        return [`${p.final ? tr("prueba final", "final test") : tr("entrenando", "training")} ${seconds} s`, track, color];
      }
      case "waiting": return [tr("¿apruebas?", "approve?"), p.says, color];
      case "queued": return [tr("en espera de turno", "next in line"), track, color];
      case "stopped": return [tr("vía descartada", "dropped"), track, color];
      case "failed": return [tr("✕ falló", "✕ failed"), track, color];
      case "done": {
        if (p.role !== "scientist") return [tr("✓ listo", "✓ done"), p.says || "", color];
        const text = p.result || tr("listo", "done");
        if (p.final && p.decision === "accepted") return [`★ ${text}`, track, "#ffe07a"];
        if (!p.decision) return [text, track, "#ffffff"];
        return ["passed_validation", "accepted"].includes(p.decision)
          ? [`✓ ${text}`, track, color] : [`✕ ${text}`, track, "#f9cdb0"];
      }
      default: return [tr(...REST.wait), "", color];
    }
  }

  // Drawing --------------------------------------------------------------------

  function box(color, x, y, w, h) {
    g.fillStyle = color;
    g.fillRect(Math.round(x), Math.round(y), w, h);
  }

  /** Draw with (x, y) as the origin, at the size of people and furniture. */
  function at(x, y, paint) {
    g.save();
    g.translate(Math.round(x), Math.round(y));
    g.scale(K, K);
    paint();
    g.restore();
  }

  function font(size, weight) {
    g.font = `${weight} ${size}px "Segoe UI", system-ui, sans-serif`;
  }

  function clip(text, size, weight, width) {
    font(size, weight);
    if (g.measureText(text).width <= width) return text;
    let short = text;
    while (short.length > 1 && g.measureText(`${short}…`).width > width) short = short.slice(0, -1);
    return `${short.trimEnd()}…`;
  }

  function write(text, x, y, size, color, weight = 600, align = "center") {
    font(size, weight);
    g.textAlign = align;
    g.fillStyle = color;
    g.fillText(text, x, y);
  }

  function room(night) {
    box(night ? "#2a2f3b" : "#cddae6", 0, 0, W, WALL);
    box(night ? "#232833" : "#bccbd9", 0, WALL - 24, W, 20);
    box(night ? "#1a1e26" : "#93a6b8", 0, WALL - 5, W, 6);
    const planks = night ? ["#3b352f", "#3f3832", "#37312c"] : ["#dcc7a5", "#e0ccab", "#d6c09c"];
    const seam = night ? "#302a26" : "#c8b18c";
    for (let row = 0; row * 16 + WALL < H; row++) {
      const y = WALL + row * 16;
      box(planks[row % 3], 0, y, W, 16);
      box(seam, 0, y, W, 1);
      for (let x = (row * 67) % 140; x < W; x += 140) box(seam, x, y, 1, 16);
    }
    box(night ? "#34405a" : "#a9c3dd", 802, 356, 256, 164); // meeting rug
    box(night ? "#3d4b69" : "#bdd3e8", 807, 361, 246, 154);
    for (let i = 0; i < 12; i++) { // dance floor
      const lit = [...crew.values()].some((p) => p.rest === "dance" && p.spot && !p.path.length);
      const on = lit && (i + Math.floor(performance.now() / 400)) % 3 === 0;
      box(on ? ["#f28bb1", "#8bc8f2", "#f2d98b"][i % 3] : night ? "#4a4458" : "#cdbfe0",
        912 + (i % 6) * 26, 608 + Math.floor(i / 6) * 24, 25, 23);
    }
    at(1088, 658, () => { // loudspeaker
      box("#23272e", -9, -34, 18, 34);
      box("#59616c", -6, -31, 12, 10);
      box("#59616c", -7, -18, 14, 14);
      box("#23272e", -3, -14, 6, 6);
    });
    for (const x of [22, 1164]) { // windows
      box("#7a5c3e", x, 18, 92, 72);
      box(night ? "#141b33" : "#9fd3f2", x + 5, 23, 82, 62);
      if (night) {
        for (const [dx, dy] of [[12, 10], [24, 32], [52, 12], [66, 42], [34, 20], [60, 50]]) box("#f5efc5", x + dx, 23 + dy, 2, 2);
        box("#f3ecc8", x + 62, 30, 11, 11);
      } else {
        box("#ffffff", x + 11, 36, 26, 7);
        box("#ffffff", x + 17, 31, 14, 6);
        box("#ffffff", x + 56, 52, 22, 6);
      }
      box("#7a5c3e", x + 44, 23, 4, 62);
      box("#8f6f4e", x - 4, 88, 100, 6);
    }
    at(130, 118, () => { // bookshelf
      const books = ["#c9553f", "#3f7fd1", "#c98a1e", "#2f9d6a", "#8a5cc2"];
      box("#6b4a2f", 0, 0, 34, 66);
      for (let shelf = 0; shelf < 3; shelf++) {
        box("#4a3220", 3, 3 + shelf * 21, 28, 17);
        for (let i = 0; i < 5; i++) {
          const tall = 11 + ((i * 7 + shelf * 5) % 5);
          box(books[(i + shelf * 2) % 5], 4 + i * 5.2, 20 + shelf * 21 - tall, 4, tall);
        }
      }
    });
    at(914, 184, () => { // coffee corner
      box("#4d5661", 2, 10, 150, 32);
      box("#8c97a3", -1, 6, 156, 6);
      box("#3e4650", 76, 13, 2, 28);
      box("#262a31", 12, -20, 26, 26);
      box("#4b525c", 16, -16, 18, 7);
      box("#d94f3d", 19, -6, 4, 4);
      box("#57c07d", 26, -6, 4, 4);
      for (const x of [54, 66, 78]) {
        box("#f4f4f4", x, -2, 8, 8);
        box("#f4f4f4", x + 8, 0, 2, 4);
      }
      box("#e8b04a", 106, -1, 30, 7);
      box("#f7d58a", 110, -5, 8, 5);
      box("#f7d58a", 122, -5, 8, 5);
    });
    for (const [x, y] of [[36, 182], [1246, 182], [1246, 660]]) at(x, y, () => plant(0, 0));
    at(...TABLE, () => { // meeting table
      box("#7d5d40", -44, -14, 88, 31);
      box("#a98560", -44, -14, 88, 24);
      box("#f8f8f8", -28, -9, 13, 10);
      box("#9aa5b1", -26, -6, 9, 1);
      box("#9aa5b1", -26, -3, 7, 1);
      box("#f8f8f8", 12, -7, 13, 10);
      box("#3f7fd1", 14, -2, 3, 4);
      box("#2f9d6a", 19, -5, 3, 7);
    });
    if (scene.mlflow) records(night);
    box(night ? "#6b5744" : "#a8835b", DOOR[0] - 38, H - 12, 76, 12); // doormat
    at(736, 670, () => { // tray of new requests
      box("#6f5136", -14, -22, 28, 22);
      box("#9a7450", -16, -26, 32, 6);
      for (let i = 0; i < Math.min(scene.pending, 10); i++) {
        box("#aab4bf", -11 + (i % 3), -29 - i * 3, 21, 3);
        box("#ffffff", -11 + (i % 3), -30 - i * 3, 21, 2);
      }
    });
    board(night);
  }

  /** The whiteboard: a kanban of the investigations. */
  function board(night) {
    const [left, top, width, height] = [196, 8, 900, 160];
    box("#6f7c89", left - 5, top - 5, width + 10, height + 10);
    box(night ? "#e3e8ed" : "#ffffff", left, top, width, height);
    const each = width / scene.board.length;
    cards = [];
    scene.board.forEach((column, n) => {
      const x = left + n * each;
      if (n) box("#c3ccd5", x, top + 6, 1, height - 12);
      box(column.color, x + 7, top + 22, each - 14, 3);
      write(`${column.name} · ${column.cards.length}`, x + each / 2, top + 16, 12.5, "#26323f", 700);
      const shownCards = column.cards.slice(0, 3);
      shownCards.forEach((card, i) => {
        const y = top + 31 + i * 40;
        box("rgb(0 0 0 / 0.18)", x + 7, y + 2, each - 12, 36);
        box(card.color || column.color, x + 6, y, each - 12, 36);
        box("rgb(255 255 255 / 0.72)", x + 10, y, each - 16, 36);
        write(clip(card.title, 12, 700, each - 26), x + 15, y + 15, 12, INK, 700, "left");
        cards.push({ x: x + 6, y, width: each - 12, height: 36, id: card.id, title: card.title });
        write(clip(card.detail, 10.5, 400, each - 26), x + 15, y + 29, 10.5, "#444b55", 400, "left");
      });
      const more = column.cards.length - shownCards.length;
      if (more > 0) write(`+${more} ${tr("más", "more")}`, x + each / 2, top + height - 1.5, 10, "#55606c", 600);
    });
  }

  /** The MLflow corner: a server, a counter with terminals and a screen with what this investigation recorded. */
  function records(night) {
    const busy = [...crew.values()].some((p) => p.stop?.at[1] >= 652 && p.stop.at[0] < 600 && !p.path.length && p.role === "scientist");
    const tick = Math.floor(performance.now() / 250);
    box(night ? "#26464f" : "#a9d6de", 212, 590, 482, 84);
    box(night ? "#2d5560" : "#bfe3e9", 217, 595, 472, 74);
    at(250, 664, () => { // server
      box("rgb(0 0 0 / 0.18)", -17, -2, 36, 4);
      box("#23272e", -16, -58, 32, 58);
      for (let row = 0; row < 5; row++) {
        box("#39404a", -13, -55 + row * 11, 26, 9);
        for (let light = 0; light < 3; light++) {
          const on = busy ? (tick + row * 2 + light) % 3 !== 0 : (row + light) % 3 === 0;
          box(on ? "#57c07d" : "#59616c", -11 + light * 4, -52 + row * 11, 2, 3);
        }
        box("#59616c", 3, -52 + row * 11, 8, 3);
      }
    });
    box("#5d6f7a", 350, 600, 242, 16); // counter
    box("#82949f", 346, 594, 250, 8);
    for (const x of [380, 470, 560]) at(x + 24, 598, () => {
      box("#23272e", -9, -15, 18, 13);
      box("#1d6f86", -7, -13, 14, 9);
      box("#8fe0ee", -5, -8, 2, 3);
      box("#8fe0ee", -1, -10, 2, 5);
      box("#8fe0ee", 3, -12, 2, 7);
      box("#23272e", -2, -2, 4, 3);
    });
    box("#23272e", 612, 604, 72, 50); // screen
    box("#0f3a47", 616, 608, 64, 42);
    box("#3e4650", 644, 654, 8, 12);
    box("#3e4650", 632, 664, 32, 4);
    write("MLflow", 648, 625, 14, "#8fe0ee", 700);
    write(`${scene.logged} ${tr("registros", "records")}`, 648, 642, 11, "#ffffff", 600);
  }

  function plant(x, y) {
    box("#a5583a", x - 8, y + 8, 16, 14);
    box("#c06f4c", x - 10, y + 6, 20, 5);
    box("#2f7d45", x - 12, y - 12, 24, 18);
    box("#3f9a55", x - 8, y - 20, 16, 16);
    box("#58b56d", x - 4, y - 16, 6, 8);
  }

  function desk(screen, tick) {
    const [x, y] = [0, 0];
    box("rgb(0 0 0 / 0.15)", x - 36, y + 12, 74, 5);
    box("#6f5136", x - 36, y - 6, 72, 20);
    box("#5d432c", x + 10, y - 2, 22, 13);
    box("#c9b08c", x + 18, y + 3, 6, 2);
    box("#a57d56", x - 38, y - 12, 76, 8);
    box("#23272e", x + 4, y - 40, 32, 25); // monitor
    box({ code: "#143c33", game: "#5fa8e8", music: "#2b1f45" }[screen] || "#3d454f", x + 6, y - 38, 28, 21);
    if (screen === "code") {
      for (let line = 0; line < 6; line++) {
        box(line % 2 ? "#7fe0c0" : "#ffd479", x + 8, y - 36 + line * 3, 4 + ((tick * 3 + line * 7) % 20), 1);
      }
    } else if (screen === "game") { // a runner that jumps over blocks
      box("#4c9a4a", x + 6, y - 21, 28, 4);
      const block = 26 - (tick % 14) * 2;
      box("#a5583a", x + 6 + block, y - 25, 3, 4);
      box("#ffd34d", x + 6 + ((block + 12) % 26), y - 33, 2, 2);
      box("#d9343a", x + 11, y - (block > 1 && block < 11 ? 31 : 25), 3, 4);
    } else if (screen === "music") {
      for (let bar = 0; bar < 6; bar++) {
        const tall = 3 + ((tick * (bar + 3) + bar * 5) % 14);
        box(["#f28bb1", "#8bc8f2", "#f2d98b"][bar % 3], x + 8 + bar * 4, y - 19 - tall, 3, tall);
      }
    }
    box("#23272e", x + 17, y - 15, 6, 4);
    box("#d6dbe1", x - 13, y - 13, 18, 4); // keyboard
    box("#f4f4f4", x - 31, y - 18, 6, 7);
  }

  function person(p, seated) {
    const seed = hash(p.id);
    const walking = p.path.length > 0;
    const step = Math.floor(p.clock * 8) % 4;
    const rest = resting(p) && !p.stop && !walking ? p.rest : "";
    const dance = rest === "dance" ? Math.floor(p.clock * 4) % 4 : -1;
    const typing = seated && (rest === "game" || ["working", "thinking"].includes(p.doing)) ? Math.floor(p.clock * 7) % 2 : 0;
    const x = -10 - (seated ? 5 : 0) + (dance >= 0 ? [-3, 0, 3, 0][dance] : 0);
    const y = -(seated ? 47 : 39) - ((walking && step % 2) || dance % 2 === 1 ? 2 : 0);
    const coat = p.doing === "stopped" ? "#9aa0a8" : CLOTHES[p.role] || "#f2f5f8";
    const shade = p.role === "scientist" && p.doing !== "stopped" ? "#d3dae2" : "rgb(0 0 0 / 0.18)";
    const accent = SHIRT[(p.role === "scientist" ? p.bench : seed) % SHIRT.length];
    const look = LOOKS[p.role] || TEAM[p.bench % TEAM.length];
    const { hair, skin, style } = look;
    if (style === "long") box(hair, x + 1, y + 3, 18, 17); // behind the head and shoulders
    if (style === "ponytail") {
      const swing = walking ? step % 2 : 0;
      box(hair, x - 2 - swing, y + 4, 5, 4);
      box(hair, x - 3 - swing, y + 7, 4, 11);
    }
    if (style === "bun") box(hair, x + 6, y - 5, 8, 6);
    if (!seated) {
      box("rgb(0 0 0 / 0.2)", x, -3, 20, 5);
      const stride = walking ? [0, 3, 0, -3][step] : dance >= 0 ? [3, 0, -3, 0][dance] : 0;
      box("#343b46", x + 4, y + 28, 5, 9 - Math.max(0, stride));
      box("#343b46", x + 11, y + 28, 5, 9 + Math.min(0, stride));
      box("#1b1e24", x + 3, y + 36 - Math.max(0, stride), 6, 3);
      box("#1b1e24", x + 11, y + 36 + Math.min(0, stride), 6, 3);
    }
    box(coat, x + 2, y + 15, 16, 15);
    box(shade, x + 15, y + 15, 3, 15);
    box(accent, x + 8, y + 15, 4, 9);
    const up = [dance === 0 || dance === 1, dance === 2 || dance === 1]; // arms in the air
    box(coat, x - 1, y + (up[0] ? 8 : 16 + typing), 4, 9);
    box(coat, x + 17, y + (up[1] ? 8 : 16 + (typing ? 0 : 1)), 4, 9);
    box(skin, x - 1, y + (up[0] ? 4 : 24 + typing), 4, 4);
    box(skin, x + 17, y + (up[1] ? 4 : 24 + (typing ? 0 : 1)), 4, 4);
    box(skin, x + 8, y + 13, 4, 3);
    box(skin, x + 4, y + 2, 12, 12); // head
    box(hair, x + 3, y, 14, 5);
    box(hair, x + 3, y + 4, 2, 5);
    box(hair, x + 15, y + 4, 2, 5);
    if (style === "long" || style === "bob") {
      const down = style === "long" ? 15 : 9;
      box(hair, x + 1, y + 3, 4, down);
      box(hair, x + 15, y + 3, 4, down);
    }
    const blink = Math.floor(p.clock * 5) % 21 === 0;
    box(INK, x + 7, y + 8, 2, blink ? 1 : 2);
    box(INK, x + 12, y + 8, 2, blink ? 1 : 2);
    if (look.beard) {
      box(hair, x + 4, y + 10, 12, 4);
      box(hair, x + 6, y + 14, 8, 1);
    }
    box(look.beard ? "#d98f80" : "rgb(120 50 40 / 0.6)", x + 9, y + 12, 3, 1);
    if (style !== "short") { // lashes
      box(INK, x + 6, y + 7, 1, 1);
      box(INK, x + 14, y + 7, 1, 1);
    }
    if (look.glasses) {
      box("#3a3f48", x + 6, y + 7, 4, 1);
      box("#3a3f48", x + 11, y + 7, 4, 1);
    }
    if (look.headset) {
      box("#3a3f48", x + 2, y + 5, 2, 5);
      box("#3a3f48", x + 3, y + 11, 4, 1);
    }
    if (p.stop?.paper) {
      box("#7b8794", x + 14, y + 17, 12, 14);
      box("#ffffff", x + 15, y + 18, 10, 12);
      for (const line of [20, 23, 26]) box("#9aa5b1", x + 17, y + line, 6, 1);
    }
    if (rest === "coffee") {
      box("#f4f4f4", x + 18, y + 20, 5, 6);
      if (Math.floor(p.clock * 3) % 2) box("rgb(255 255 255 / 0.7)", x + 20, y + 15, 1, 4);
    }
    if (rest === "music" || rest === "dance") {
      if (rest === "music") { // headphones
        box("#d9343a", x + 3, y - 1, 14, 2);
        box("#d9343a", x + 1, y + 5, 3, 6);
        box("#d9343a", x + 16, y + 5, 3, 6);
      }
      for (const [side, phase] of [[-7, 0], [24, 0.5]]) { // notes that rise
        const lift = ((p.clock * 0.6 + phase) % 1) * 16;
        box("#7a4bb0", x + side, y + 14 - lift, 3, 2);
        box("#7a4bb0", x + side + 2, y + 8 - lift, 1, 7);
        box("#7a4bb0", x + side + 2, y + 8 - lift, 3, 1);
      }
    }
    p.top = Math.round(p.y) + y * K;
  }

  /** Bubbles rise until they no longer cover one another. */
  function bubbles(people) {
    const placed = [];
    for (const p of people) {
      const [title, more, color] = words(p);
      const room_ = p.role === "you" ? 230 : 150;
      const head = clip(title, 12.5, 700, room_);
      const detail = more ? clip(more, 11, 400, room_) : "";
      font(12.5, 700);
      let width = g.measureText(head).width;
      font(11, 400);
      width = Math.ceil(Math.max(width, detail ? g.measureText(detail).width : 0)) + 14;
      const height = detail ? 34 : 20;
      const x = Math.max(2, Math.min(W - width - 2, Math.round(p.x - width / 2)));
      let y = p.top - height - 7;
      for (let pass = 0; pass < placed.length + 1; pass++) {
        const hit = placed.find((b) => x < b.x + b.width + 2 && b.x < x + width + 2
          && y < b.y + b.height + 2 && b.y < y + height + 2);
        if (!hit) break;
        y = hit.y - height - 3;
      }
      y = Math.max(2, y);
      placed.push({ x, y, width, height });
      box(INK, p.x - 1, y + height, 2, Math.max(0, p.top - y - height - 2));
      box(INK, x - 1, y, width + 2, height);
      box(INK, x, y - 1, width, height + 2);
      box(color, x, y, width, height);
      write(head, x + width / 2, y + 14.5, 12.5, INK, 700);
      if (detail) write(detail, x + width / 2, y + 28, 11, "#444b55", 400);
    }
  }

  function draw() {
    const width = Math.round((canvas.clientWidth || W) * (devicePixelRatio || 1));
    scale = width / W;
    if (canvas.width !== width) {
      canvas.width = width;
      canvas.height = Math.round(H * scale);
    }
    g.setTransform(scale, 0, 0, scale, 0, 0);
    const night = dark.matches;
    room(night);
    const people = [...crew.values()].sort((a, b) => a.y - b.y || a.x - b.x);
    const benches = Math.max(3, people.filter((p) => p.role === "scientist").length);
    const spots = [...Object.values(DESKS), ...BENCHES.slice(0, benches)];
    const seated = new Map();
    for (const p of people) if (!p.path.length && !p.stop && spots.includes(p.goal)) seated.set(p.goal, p);
    // Back to front, so that whoever stands closer covers what is behind.
    const layers = [
      ...spots.map((spot) => [spot[1], () => {
        const owner = seated.get(spot);
        if (owner) at(owner.x, owner.y, () => person(owner, true));
        const rest = owner && resting(owner) ? owner.rest : "";
        const screen = owner && ["working", "thinking"].includes(owner.doing) ? "code" : rest;
        at(...spot, () => desk(screen, Math.floor(performance.now() / 160)));
      }]),
      ...people.filter((p) => seated.get(p.goal) !== p).map((p) => [p.y, () => at(p.x, p.y, () => person(p, false))]),
      ...PETS.map((pet) => [pet.y, () => at(pet.x, pet.y, () => drawPet(pet))]),
    ].sort((a, b) => a[0] - b[0]);
    for (const [, paint] of layers) paint();
    for (const p of people) {
      const y = seated.get(p.goal) === p ? p.y + 34 : p.y + 15;
      write(clip(p.name, 12, 600, 140), p.x, Math.min(H - 3, y), 12, night ? "#f2f2f2" : INK);
    }
    bubbles(people);
  }

  function frame(now) {
    if (!canvas.isConnected) {
      running = false;
      return;
    }
    const seconds = Math.min(0.2, (now - last) / 1000);
    if (seconds >= 0.03) {
      last = now;
      for (const p of crew.values()) move(p, seconds);
      for (const pet of PETS) wander(pet, seconds);
      draw();
    }
    requestAnimationFrame(frame);
  }

  function start() {
    draw();
    if (calm.matches || running) return;
    running = true;
    last = performance.now();
    requestAnimationFrame(frame);
  }

  function cardAt(event) {
    const [x, y] = [(event.offsetX * W) / canvas.clientWidth, (event.offsetY * H) / canvas.clientHeight];
    return cards.find((c) => x >= c.x && x < c.x + c.width && y >= c.y && y < c.y + c.height);
  }

  canvas.addEventListener("mousemove", (event) => {
    const card = cardAt(event);
    canvas.style.cursor = card?.id ? "pointer" : "";
    if (canvas.title !== (card?.title || "")) canvas.title = card?.title || "";
  });
  canvas.addEventListener("click", (event) => {
    const card = cardAt(event);
    if (card?.id) location.hash = card.id;
  });

  return { canvas, update };
})();
