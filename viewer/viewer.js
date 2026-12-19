import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const params = new URLSearchParams(location.search);
const TEASER = params.has("teaser");
if (TEASER) document.body.classList.add("teaser");

const LABELS = { before: "Before", kenichi: "Kenichi's cut", cut: "Cut until clean", push_apart: "push_apart" };
const $ = (id) => document.getElementById(id);

// ---------- renderer, camera, two scenes sharing one camera ----------
const canvas = $("view");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: TEASER });
renderer.setPixelRatio(TEASER ? 1 : Math.min(devicePixelRatio, 2));  // teaser frames: exactly 1920x1080
renderer.localClippingEnabled = true;
renderer.setClearColor(0x1c2530);

const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 5000);
camera.up.set(0, 0, 1);  // the meshes are in scanner (RAS) coordinates: z is up
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.autoRotateSpeed = 1.2;

const slicePlane = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 1e6);

function makeSide() {
  const scene = new THREE.Scene();
  scene.add(new THREE.HemisphereLight(0xdfe8f0, 0x2a3440, 1.1));
  const key = new THREE.DirectionalLight(0xffffff, 1.6);
  scene.add(key, key.target);
  const group = new THREE.Group();
  scene.add(group);
  return { scene, key, group, view: null };
}
const sides = { left: makeSide(), right: makeSide() };

// ---------- data ----------
const cache = new Map();
async function loadGeometry(file) {
  if (!cache.has(file)) {
    cache.set(file, fetch(`data/${file}`, { cache: "no-cache" }).then((r) => {
      if (!r.ok) throw new Error(`${file}: ${r.status}`);
      return r.arrayBuffer();
    }).then((buf) => {
      const [nv, nf] = new Uint32Array(buf, 0, 2);
      const pos = new Float32Array(buf, 8, nv * 3);
      const idx = new Uint32Array(buf, 8 + nv * 12, nf * 3);
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setIndex(new THREE.BufferAttribute(idx, 1));
      g.computeVertexNormals();
      g.computeBoundingBox();
      return g;
    }).catch((err) => { cache.delete(file); throw err; }));  // so a retry fetches again
  }
  return cache.get(file);
}

function material(layer) {
  const m = new THREE.MeshStandardMaterial({
    color: layer.color, roughness: layer.crossing ? 0.5 : 0.75, metalness: 0,
    side: THREE.DoubleSide, clippingPlanes: [slicePlane],
    wireframe: state.wire && !layer.crossing,
    transparent: layer.opacity !== undefined, opacity: layer.opacity ?? 1,
    depthWrite: layer.opacity === undefined,
  });
  if (layer.crossing) {
    m.emissive = new THREE.Color(layer.color).multiplyScalar(0.35);
    m.polygonOffset = true; m.polygonOffsetFactor = -2; m.polygonOffsetUnits = -2;
  }
  return m;
}

// ---------- state ----------
const state = { scenes: [], scene: null, left: "before", right: "push_apart",
                crossings: true, wire: false, split: 0.5, half: 20 };

async function showView(sideName, viewName) {
  const side = sides[sideName];
  const view = state.scene.views.find((v) => v.name === viewName);
  side.view = view;
  const meshes = (await Promise.all(view.layers.map(async (layer) => {
    const geometry = await loadGeometry(layer.file);
    const mesh = new THREE.Mesh(geometry, material(layer));
    mesh.userData.layer = layer;
    mesh.visible = !layer.crossing || state.crossings;
    return [mesh];
  }))).flat();
  if (side.view !== view) return; // a newer choice arrived while loading
  side.group.clear();
  meshes.forEach((m) => side.group.add(m));
  side.group.position.set(...state.scene.center.map((c) => -c));
  updateStats();
}

// Frame on each side's main surface (the first layer: brain or gray matter),
// so the brainstem in the white matter doesn't push the view off-center.
function sceneBox() {
  const box = new THREE.Box3();
  for (const s of Object.values(sides)) if (s.group.children[0]) box.expandByObject(s.group.children[0]);
  return box;
}

function frame() {
  const box = sceneBox();
  if (box.isEmpty()) return;
  const sphere = box.getBoundingSphere(new THREE.Sphere());
  state.half = Math.max(...box.getSize(new THREE.Vector3()).toArray()) / 2;
  const visible = (innerWidth - railRight()) / innerHeight;
  const dist = sphere.radius / Math.sin(THREE.MathUtils.degToRad(camera.fov / 2)) / Math.min(1, visible) * 0.8;
  controls.target.copy(sphere.center);
  // Sliced scenes are looked at from the cut side, a little from above.
  const dir = state.scene.view
    ? new THREE.Vector3(...state.scene.view).normalize()
    : state.scene.slice
    ? sliceAxis().add(new THREE.Vector3(0.45, 0.45, 0.45).sub(sliceAxis().multiplyScalar(0.45))).normalize()
    : new THREE.Vector3(0.3, -0.55, 0.8).normalize();  // from above, a little from the front and side
  camera.position.copy(sphere.center).add(dir.multiplyScalar(dist));
  camera.near = dist / 100; camera.far = dist * 10; camera.updateProjectionMatrix();
  controls.update();
  applySlice();
}

async function selectScene(key, left, right) {
  state.scene = state.scenes.find((s) => s.key === key) || state.scenes[0];
  const names = state.scene.views.map((v) => v.name);
  state.left = names.includes(left) ? left : names[0];
  state.right = names.includes(right) ? right : names[names.length - 1];
  for (const b of $("scenes").children) b.setAttribute("aria-checked", b.dataset.key === state.scene.key);
  for (const id of ["left", "right"]) {
    $(id).replaceChildren(...names.map((n) => new Option(LABELS[n] || n, n)));
    $(id).value = state[id];
  }
  $("slice").value = Math.round((state.scene.slice?.at ?? 1) * 100);
  $("loading").textContent = "Loading meshes";
  $("loading").hidden = false;
  try {
    await Promise.all([showView("left", state.left), showView("right", state.right)]);
  } catch (err) {
    $("loading").textContent = `Could not load the meshes (${err.message}). Pick the example again to retry.`;
    return;
  }
  $("loading").hidden = true;
  frame();
  syncUrl();
}

function syncUrl() {
  if (TEASER) return;
  const p = new URLSearchParams({ scene: state.scene.key, left: state.left, right: state.right });
  history.replaceState(null, "", `?${p}`);
}

function showError(err) {
  $("loading").textContent = `Could not load the meshes (${err.message}). Choose the method again to retry.`;
  $("loading").hidden = false;
}

// ---------- notes and stats ----------
function updateStats() {
  for (const name of ["left", "right"]) {
    const view = sides[name].view;
    if (!view) continue;
    const rows = Object.entries(view.stats).map(([k, v]) =>
      `<div class="row"><span>${k}</span></div><div class="num${/rossing/.test(k) && v !== "0" ? " bad" : ""}">${v}</div>`).join("");
    $(`stat-${name}`).innerHTML = `<span class="name">${LABELS[view.name] || view.name}</span>${rows}`;
    $(`note-${name}`).innerHTML = `<b>${name === "left" ? "Left" : "Right"}:</b> ${view.note}`;
  }
  placeOverlays();
}

// ---------- divider ----------
const divider = $("divider");
function railRight() {
  const r = $("rail").getBoundingClientRect();
  return TEASER || innerWidth <= 760 ? 0 : r.right;
}
function splitX() { return Math.round(innerWidth * state.split); }
function placeOverlays() {
  const x = splitX();
  divider.style.left = `${x}px`;
  divider.setAttribute("aria-valuenow", Math.round(state.split * 100));
  const L = $("stat-left"), R = $("stat-right");
  // Each box sits beside the line on its own side, and hides when that side
  // is too narrow to hold it.
  L.style.left = `${x - L.offsetWidth - 14}px`;
  R.style.left = `${x + 14}px`;
  L.style.visibility = x - railRight() >= L.offsetWidth + 26 ? "visible" : "hidden";
  R.style.visibility = innerWidth - x >= R.offsetWidth + 26 ? "visible" : "hidden";
}
function setSplit(s) {
  const min = (railRight() + 4) / innerWidth;
  state.split = Math.min(1, Math.max(TEASER ? 0 : min, s));
  placeOverlays();
}
divider.addEventListener("pointerdown", (e) => {
  divider.setPointerCapture(e.pointerId);
  const move = (ev) => setSplit(ev.clientX / innerWidth);
  divider.addEventListener("pointermove", move);
  divider.addEventListener("pointerup", () => divider.removeEventListener("pointermove", move), { once: true });
});
divider.addEventListener("keydown", (e) => {
  const step = e.shiftKey ? 0.1 : 0.02;
  if (e.key === "ArrowLeft") setSplit(state.split - step);
  else if (e.key === "ArrowRight") setSplit(state.split + step);
  else return;
  e.preventDefault();
});

// ---------- controls in the rail ----------
function sliceAxis() {
  return new THREE.Vector3(...(state.scene?.slice?.axis || [1, 0, 0]));
}
function applySlice() {
  const v = Number($("slice").value) / 100, axis = sliceAxis();
  // Keep what lies before the plane along the axis; 100 shows everything.
  slicePlane.normal.copy(axis).negate();
  slicePlane.constant = v >= 1 ? 1e6 : controls.target.dot(axis) + (v * 2 - 1) * state.half;
}
$("slice").addEventListener("input", applySlice);
$("left").addEventListener("change", (e) => { state.left = e.target.value; showView("left", state.left).catch(showError); syncUrl(); });
$("right").addEventListener("change", (e) => { state.right = e.target.value; showView("right", state.right).catch(showError); syncUrl(); });
$("crossings").addEventListener("change", (e) => {
  state.crossings = e.target.checked;
  for (const s of Object.values(sides)) s.group.children.forEach((m) => { if (m.userData.layer.crossing) m.visible = state.crossings; });
});
$("wire").addEventListener("change", (e) => {
  state.wire = e.target.checked;
  for (const s of Object.values(sides)) s.group.children.forEach((m) => { if (!m.userData.layer.crossing) m.material.wireframe = state.wire; });
});
$("spin").addEventListener("change", (e) => { controls.autoRotate = e.target.checked; });
$("reset").addEventListener("click", frame);

// ---------- render loop ----------
function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  // Center the mesh in the part of the window the rail doesn't cover.
  camera.setViewOffset(w, h, -railRight() / 2, 0, w, h);
  camera.updateProjectionMatrix();
  placeOverlays();
}
addEventListener("resize", resize);

function draw() {
  const w = innerWidth, h = innerHeight, x = splitX();
  for (const s of Object.values(sides)) {
    s.key.position.copy(camera.position);
    s.key.target.position.copy(controls.target);
  }
  renderer.setScissorTest(true);
  renderer.setViewport(0, 0, w, h);
  renderer.setScissor(0, 0, x, h);
  renderer.render(sides.left.scene, camera);
  renderer.setScissor(x, 0, w - x, h);
  renderer.render(sides.right.scene, camera);
  if (TEASER && x > 0 && x < w) {  // the wipe line, drawn into the picture itself
    renderer.setScissor(x - 1, 0, 2, h);
    renderer.setClearColor(0xe6ebf0); renderer.clear();
    renderer.setClearColor(0x1c2530);
  }
}

let last = performance.now();
function loop(now) {
  const dt = (now - last) / 1000; last = now;
  if (TEASER && !window.__frameMode) teaserStep(now / 1000);
  else controls.update(dt);
  draw();
  requestAnimationFrame(loop);
}

// ---------- teaser: no UI, the wipe sweeps across while the view turns ----------
// Two shots, 7.5 s each: the whole brain, then gray + white matter sliced open.
const SHOTS = [{ scene: "overview", left: "before", right: "push_apart" },
               { scene: "layers", left: "before", right: "push_apart" }];
let teaserShot = -1, teaserReady = false, base = null;
async function teaserStep(t) {
  const len = 7.5, k = Math.min(SHOTS.length - 1, Math.floor(t / len)), u = (t % len) / len;
  if (k !== teaserShot) {
    teaserShot = k; teaserReady = false;
    const s = SHOTS[k];
    await selectScene(s.scene, s.left, s.right);
    base = camera.position.clone().sub(controls.target);
    teaserReady = true;
  }
  if (!teaserReady) return;
  const ease = (x) => x * x * (3 - 2 * x);
  state.split = 1 - ease(Math.min(1, Math.max(0, (u - 0.2) / 0.6)));
  placeOverlays();
  const angle = -0.9 + 1.4 * u;
  const p = base.clone().applyAxisAngle(camera.up, angle).multiplyScalar(1.05 - 0.08 * u);
  camera.position.copy(controls.target).add(p);
  camera.lookAt(controls.target);
}
// For recording frame by frame: await renderTeaserAt(seconds), then read the canvas.
window.renderTeaserAt = async (t) => {
  window.__frameMode = true;
  await teaserStep(t);
  while (!teaserReady) { await new Promise((r) => setTimeout(r, 20)); await teaserStep(t); }
  draw();
};

// ---------- start ----------
async function start() {
  state.scenes = await (await fetch("data/scenes.json", { cache: "no-cache" })).json();
  $("scenes").replaceChildren(...state.scenes.map((s) => {
    const b = document.createElement("button");
    b.type = "button"; b.role = "radio"; b.dataset.key = s.key; b.textContent = s.title;
    b.addEventListener("click", () => selectScene(s.key));
    return b;
  }));
  resize();
  state.split = (railRight() + innerWidth) / 2 / innerWidth;
  if (!TEASER) await selectScene(params.get("scene") || "overview", params.get("left"), params.get("right"));
  requestAnimationFrame(loop);
}
start().catch((err) => {
  $("loading").hidden = false;
  $("loading").textContent = `Could not load the meshes (${err.message}). Reload the page to try again.`;
});
