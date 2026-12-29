/* 3D body console: shows the scan-derived anatomy (vh-body3d.js) and colours each
 * structure by what the running PBPK patient (demo-app.js) says about its tissue. */
(function () {
  "use strict";
  const $ = (s) => document.querySelector(s), APP = window.VH_APP, SRC = window.VH_ANATOMY || {};
  const wrap = $("#b3-view"), canvas = $("#b3-canvas"), tip = $("#b3-tip"), msg = $("#b3-msg");
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // Conventional atlas colours. Vessels follow oxygenation: pulmonary arteries are blue.
  const KIND = {
    skin: [214, 172, 148], hair: [74, 58, 50], lip: [186, 112, 104], muscle: [168, 74, 66], tendon: [222, 208, 186], fat: [232, 205, 128],
    bone: [230, 219, 192], cartilage: [186, 206, 210], tooth: [244, 240, 228], gum: [204, 122, 122],
    artery: [204, 52, 46], vein: [62, 92, 168], portal: [104, 84, 160], blood_a: [204, 52, 46], blood_v: [62, 92, 168],
    heart: [172, 62, 60], valve: [232, 214, 188], lung: [218, 158, 158], airway: [206, 214, 210], brain: [218, 176, 164], white: [236, 226, 206],
    csf: [120, 170, 200], nerve: [232, 204, 110], liver: [138, 62, 48], gall: [96, 132, 72], pancreas: [220, 178, 122], spleen: [124, 52, 74],
    kidney: [146, 68, 58], gut: [214, 148, 128], colon: [196, 134, 108], eye: [240, 240, 238], iris: [92, 112, 128], other: [196, 160, 140],
  };
  const LAYERS = [["skin", "Skin"], ["muscle", "Muscle"], ["skeleton", "Skeleton"], ["organ", "Organs"], ["artery", "Arteries"], ["vein", "Veins"]];
  // 0 hidden, 1 see-through, 2 solid
  const VIEWS = {
    organs: { skin: 1, muscle: 0, skeleton: 0, organ: 2, artery: 2, vein: 2 },
    skin: { skin: 2, muscle: 0, skeleton: 0, organ: 0, artery: 0, vein: 0 },
    muscles: { skin: 0, muscle: 2, skeleton: 2, organ: 2, artery: 0, vein: 0 },
    skeleton: { skin: 1, muscle: 0, skeleton: 2, organ: 0, artery: 0, vein: 0 },
    vessels: { skin: 1, muscle: 0, skeleton: 0, organ: 0, artery: 2, vein: 2 },
    section: { skin: 2, muscle: 2, skeleton: 2, organ: 2, artery: 2, vein: 2 },
  };
  const ROWS = [["arterial", "Arterial blood"], ["venous", "Venous blood"], ["lung", "Lungs"], ["heart", "Heart"], ["brain", "Brain"], ["liver", "Liver"],
    ["kidney", "Kidneys"], ["gut", "Gut wall"], ["spleen", "Spleen"], ["pancreas", "Pancreas"], ["muscle", "Muscle"], ["bone", "Bone"], ["skin", "Skin"], ["adipose", "Fat"], ["rest", "Other tissue"]];
  const LABEL = Object.fromEntries(ROWS);

  let viewer, sex = null, loading = null, layers = { ...VIEWS.organs }, viewName = "organs", colour = "drug", picked = null, cutAxis = "x", cutPos = 0.5, visible = true, lastColour = 0;
  const models = {};
  try { viewer = new VHBody3D.Viewer(canvas); }
  catch (e) { msg.textContent = "The 3D view needs WebGL2, which this browser or device doesn't offer. Everything else on the page still works."; return; }

  // --- colour
  const STOPS = [[0, [62, 72, 96]], [0.45, [150, 60, 72]], [0.75, [226, 78, 62]], [1, [255, 204, 128]]];
  function ramp(t) {
    let i = 1; while (i < STOPS.length - 1 && t > STOPS[i][0]) i++;
    const [a, A] = STOPS[i - 1], [b, B] = STOPS[i], k = Math.max(0, Math.min(1, (t - a) / (b - a)));
    return A.map((v, j) => Math.round(v + (B[j] - v) * k));
  }
  $("#b3-ramp").style.background = `linear-gradient(90deg, ${STOPS.map(([t, c]) => `rgb(${c}) ${t * 100}%`).join(", ")})`;

  function restyle() {
    if (!viewer.model) return;
    const drug = colour === "drug", s = APP.levels(), heat = {};
    if (drug) for (const [k] of ROWS) heat[k] = ramp(APP.heat(s.ng_ml[k], s.cmax));
    viewer.style((p) => {
      let m = picked ? (p.tissue === picked ? 2 : p.layer === "skin" ? 1 : 0) : layers[p.layer];
      if (m === 1 && p.kind === "hair") m = 0;
      // The female scan's organs are open surfaces with no inside to show, so the cut opens only her skin.
      if (m === 2 && sex === "female" && p.layer !== "skin") m = 3;
      const c = drug ? heat[p.tissue] : KIND[p.kind] || KIND.other;
      return [c[0], c[1], c[2], m];
    });
  }

  // --- cutaway
  const AXES = { x: [1, 0, 0], y: [0, 1, 0], z: [0, 0, 1] };
  function applyCut() {
    const on = viewName === "section" && !picked;
    $("#b3-cut").hidden = !on;
    if (!on || !viewer.model) { viewer.setCut(null); return; }
    const skin = viewer.model.head.parts.find((p) => p.tissue === "skin"), a = "xyz".indexOf(cutAxis);
    viewer.setCut({ normal: AXES[cutAxis], at: skin.lo[a] + (skin.hi[a] - skin.lo[a]) * cutPos });
  }

  // --- framing
  const everything = () => viewer.model.head.parts.filter((p) => p.tissue === "skin");
  function reframe(yaw, pitch) {
    if (!viewer.model) return;
    const parts = picked ? viewer.model.head.parts.filter((p) => p.tissue === picked) : everything();
    viewer.frame(parts.length ? parts : everything(), yaw, pitch, picked ? 1.35 : 1.08);
    if (reduceMotion) viewer.snap();
  }

  function sync() {
    document.querySelectorAll("[data-b3-view]").forEach((b) => b.setAttribute("aria-pressed", !picked && b.dataset.b3View === viewName));
    document.querySelectorAll("[data-b3-colour]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.b3Colour === colour));
    document.querySelectorAll("[data-b3-axis]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.b3Axis === cutAxis));
    document.querySelectorAll("[data-b3-layer]").forEach((b) => {
      const m = layers[b.dataset.b3Layer]; b.dataset.mode = m; b.setAttribute("aria-pressed", m > 0);
      b.title = `${["Hidden", "See-through", "Solid"][m]}. Click to change.`; b.disabled = !!picked;
    });
    document.querySelectorAll("[data-b3-row]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.b3Row === picked));
    $("#b3-clear").hidden = !picked; $("#b3-legend").hidden = colour !== "drug";
    applyCut(); restyle();
  }
  function setView(v) {
    viewName = v; layers = { ...VIEWS[v] }; picked = null; sync();
    if (v === "section") reframe(cutAxis === "x" ? 1.1 : cutAxis === "z" ? 0.35 : 0.5, cutAxis === "y" ? 0.75 : 0.08); else reframe();
  }
  function pickTissue(t) {
    if (t && !viewer.model.head.parts.some((p) => p.tissue === t)) return;
    picked = picked === t ? null : t; sync(); reframe();
  }

  // --- controls
  for (const [k, label] of LAYERS) {
    const b = document.createElement("button"); b.type = "button"; b.className = "b3-layer"; b.dataset.b3Layer = k; b.textContent = label;
    b.addEventListener("click", () => { layers[k] = (layers[k] + 2) % 3; if (viewName !== "section") viewName = ""; sync(); });
    $("#b3-layers").appendChild(b);
  }
  for (const [k, label] of ROWS) {
    const b = document.createElement("button"); b.type = "button"; b.className = "b3-row"; b.dataset.b3Row = k;
    b.innerHTML = `<i></i><span>${label}</span><em></em>`; b.addEventListener("click", () => pickTissue(k)); $("#b3-rows").appendChild(b);
  }
  document.querySelectorAll("[data-b3-view]").forEach((b) => b.addEventListener("click", () => setView(b.dataset.b3View)));
  document.querySelectorAll("[data-b3-colour]").forEach((b) => b.addEventListener("click", () => { colour = b.dataset.b3Colour; sync(); }));
  document.querySelectorAll("[data-b3-axis]").forEach((b) => b.addEventListener("click", () => { cutAxis = b.dataset.b3Axis; cutPos = cutAxis === "y" ? 0.72 : 0.5; $("#b3-cutpos").value = cutPos; setView("section"); }));
  document.querySelectorAll("[data-b3-turn]").forEach((b) => b.addEventListener("click", () => reframe(+b.dataset.b3Turn * Math.PI / 180, 0)));
  document.querySelectorAll("[data-b3-dose]").forEach((b) => b.addEventListener("click", () => $("#" + b.dataset.b3Dose).click()));
  $("#b3-cutpos").addEventListener("input", (e) => { cutPos = +e.target.value; applyCut(); });
  $("#b3-clear").addEventListener("click", () => pickTissue(picked));
  $("#b3-in").addEventListener("click", () => viewer.zoom(0.8)); $("#b3-out").addEventListener("click", () => viewer.zoom(1.25));

  // --- pointer: one finger or left button turns, two fingers or right button moves and zooms
  const fingers = new Map(); let moved = 0, active = false, lastPick = 0;
  const at = (e) => { const r = canvas.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
  canvas.addEventListener("pointerdown", (e) => { fingers.set(e.pointerId, [e.clientX, e.clientY]); moved = 0; active = true; canvas.setPointerCapture(e.pointerId); tip.hidden = true; });
  canvas.addEventListener("pointermove", (e) => {
    const f = fingers.get(e.pointerId);
    if (!f) { if (e.pointerType === "mouse" && performance.now() - lastPick > 90) { lastPick = performance.now(); hover(e); } return; }
    const dx = e.clientX - f[0], dy = e.clientY - f[1]; moved += Math.abs(dx) + Math.abs(dy);
    if (fingers.size === 2) {
      const other = [...fingers].find(([id]) => id !== e.pointerId)[1];
      viewer.zoom(Math.hypot(f[0] - other[0], f[1] - other[1]) / Math.max(1, Math.hypot(e.clientX - other[0], e.clientY - other[1]))); viewer.pan(dx / 2, dy / 2);
    } else if (e.buttons & 2 || e.shiftKey) viewer.pan(dx, dy); else viewer.orbit(dx, dy);
    fingers.set(e.pointerId, [e.clientX, e.clientY]);
  });
  const up = (e) => { const had = fingers.delete(e.pointerId); if (had && e.type === "pointerup" && moved < 5) hover(e); };
  canvas.addEventListener("pointerup", up); canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("pointerleave", () => { tip.hidden = true; active = false; });
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  // The page keeps scrolling over the picture until you have clicked into it.
  canvas.addEventListener("wheel", (e) => { if (!active && !e.ctrlKey) return; e.preventDefault(); viewer.zoom(Math.exp(e.deltaY * 0.0012)); }, { passive: false });
  canvas.addEventListener("keydown", (e) => {
    const k = { ArrowLeft: [-24, 0], ArrowRight: [24, 0], ArrowUp: [0, -24], ArrowDown: [0, 24] }[e.key];
    if (k) viewer.orbit(-k[0], k[1]); else if (e.key === "+" || e.key === "=") viewer.zoom(0.85); else if (e.key === "-") viewer.zoom(1.18); else return;
    e.preventDefault();
  });
  function hover(e) {
    const [x, y] = at(e), p = viewer.pick(x, y);
    canvas.style.cursor = p ? "pointer" : "grab";
    if (!p) { tip.hidden = true; return; }
    const c = APP.levels().ng_ml[p.tissue];
    tip.innerHTML = "<b></b><span></span>"; tip.firstChild.textContent = p.name; tip.lastChild.textContent = `${LABEL[p.tissue]} · ${APP.fmt(c)} ng/mL`;
    tip.hidden = false;
    tip.style.left = Math.min(x + 14, canvas.clientWidth - tip.offsetWidth - 8) + "px"; tip.style.top = Math.max(8, Math.min(y + 14, canvas.clientHeight - tip.offsetHeight - 8)) + "px";
  }

  // --- patient -> body
  const NOTE = {
    male: "Body scan: adult man (BodyParts3D, © The Database Center for Life Science). Fat isn't outlined in this scan.",
    female: "Body scan: adult woman (Human Reference Atlas, HuBMAP / NLM Visible Human). This scan has no arms, ribs or skull in its skeleton, no stomach, and almost no muscle. Fat shows the breasts only. Cutaway opens the skin and leaves her organs whole.",
  };
  async function load(which) {
    if (!models[which]) {
      const s = atob(SRC[which]), b = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i);
      models[which] = viewer.prepare(await VHBody3D.decode(b)); delete SRC[which];
    }
    return models[which];
  }
  async function patientChanged() {
    const ind = APP.individual(), want = ind.sex; loading = want;
    if (!models[want]) { msg.textContent = "Loading the body…"; msg.hidden = false; }
    let m;
    try { m = await load(want); } catch (e) { msg.textContent = "The body model couldn't be loaded: " + e.message; msg.hidden = false; return; }
    if (loading !== want) return;
    const first = sex === null, changed = sex !== want; sex = want;
    m.scale = ind.height / 100 / m.head.height_m;
    viewer.show(m); msg.hidden = true;
    if (picked && !m.head.parts.some((p) => p.tissue === picked)) picked = null;
    const has = new Set(m.head.parts.map((p) => p.tissue));
    document.querySelectorAll("[data-b3-row]").forEach((b) => { b.disabled = !has.has(b.dataset.b3Row); });
    const mus = document.querySelector('[data-b3-view="muscles"]'); mus.disabled = want === "female"; mus.title = mus.disabled ? "The female scan has almost no muscle" : "";
    if (mus.disabled && viewName === "muscles") { viewName = "organs"; layers = { ...VIEWS.organs }; }
    $("#b3-who").textContent = `${ind.label} · drawn to scale at ${ind.height.toFixed(0)} cm`;
    $("#b3-note").textContent = NOTE[want] + " Size follows the patient's height; build isn't adjusted for weight.";
    sync();
    if (first || changed) { reframe(first ? 0.35 : undefined, first ? 0.04 : undefined); viewer.snap(); }
  }
  APP.onPatient = patientChanged;
  if ("IntersectionObserver" in window) new IntersectionObserver((e) => { visible = e[e.length - 1].isIntersecting; }).observe(wrap);

  // called from the page's frame loop
  APP.frame3d = function (now, dt) {
    if (now - lastColour > 160) {
      lastColour = now; const s = APP.levels();
      if (colour === "drug" && visible) restyle();
      document.querySelectorAll("[data-b3-row]").forEach((b) => {
        const c = s.ng_ml[b.dataset.b3Row]; b.lastChild.textContent = APP.fmt(c);
        b.firstChild.style.background = `rgb(${ramp(APP.heat(c, s.cmax))})`; b.style.setProperty("--w", (APP.heat(c, s.cmax) * 100).toFixed(1) + "%");
      });
      $("#b3-time").textContent = `${Math.floor(s.time_h)} h ${String(Math.floor((s.time_h % 1) * 60)).padStart(2, "0")} min`;
      $("#b3-lo").textContent = APP.fmt(s.cmax / 1000); $("#b3-hi").textContent = APP.fmt(s.cmax) + " ng/mL";
    }
    if (visible) viewer.render(dt);
  };
  window.VH_VIEWER = viewer;
  patientChanged();
})();
