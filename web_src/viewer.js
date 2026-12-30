import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

const wrap = document.getElementById('canvas-wrap');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingStatus = document.getElementById('loading-status');
const statPoly = document.getElementById('stat-poly');

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.NeutralToneMapping;
renderer.toneMappingExposure = 1.00;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
wrap.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
const room = new RoomEnvironment();
const envRenderTarget = pmrem.fromScene(room, 0.04);
scene.environment = envRenderTarget.texture;
room.dispose();
pmrem.dispose();

const camera = new THREE.PerspectiveCamera(34, window.innerWidth / window.innerHeight, 0.05, 40);
camera.position.set(0.0, 1.05, 3.35);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.minDistance = 0.55;
controls.maxDistance = 8.0;
controls.target.set(0, 0.78, 0);
const reduced = matchMedia('(prefers-reduced-motion: reduce)').matches;
controls.autoRotate = !reduced;
controls.autoRotateSpeed = 0.85;

// Studio lights
const hemiLight = new THREE.HemisphereLight(0xfffaf7, 0x766866, 0.68);
const keyLight = new THREE.DirectionalLight(0xfff5eb, 1.65);
keyLight.position.set(2.4, 4.2, 3.2);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.bias = -0.00015;
keyLight.shadow.normalBias = 0.0015;
keyLight.shadow.radius = 2;

const fillLight = new THREE.DirectionalLight(0xf2f3ff, 0.72);
fillLight.position.set(-2.8, 2.2, 1.8);

const rimLight = new THREE.DirectionalLight(0xe3ddff, 0.80);
rimLight.position.set(-1.4, 2.8, -3.2);

scene.add(hemiLight, keyLight, fillLight, rimLight);

// Soft ground contact plane
const groundGeo = new THREE.CircleGeometry(3.2, 64);
const groundMat = new THREE.ShadowMaterial({ opacity: 0.36 });
const ground = new THREE.Mesh(groundGeo, groundMat);
ground.rotation.x = -Math.PI / 2;
ground.position.y = -0.1101;
ground.receiveShadow = true;
scene.add(ground);

// Subtle ambient dust particles
const particleCount = 140;
const pPos = new Float32Array(particleCount * 3);
for (let i = 0; i < particleCount; i++) {
  const r = 0.7 + Math.random() * 2.2;
  const a = Math.random() * Math.PI * 2;
  pPos[i * 3] = Math.cos(a) * r;
  pPos[i * 3 + 1] = -0.05 + Math.random() * 2.2;
  pPos[i * 3 + 2] = Math.sin(a) * r;
}
const pGeo = new THREE.BufferGeometry();
pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
const pMat = new THREE.PointsMaterial({ color: 0xcbb7ff, size: 0.02, transparent: true, opacity: 0.55, depthWrite: false });
const particles = new THREE.Points(pGeo, pMat);
scene.add(particles);

// State
let rootGroup = null;
const pedestalMeshes = [];
const allMeshes = [];
let glbArrayBuffer = null;
let camAnim = null;

function base64ToArrayBuffer(b64) {
  const bin = atob(b64);
  const len = bin.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

const directions = {
  front: [0, .05, 1], threeQuarter: [.76, .15, 1], left: [-1, .06, 0],
  back: [0, .075, -1], reset: [0, .08, 1],
};
let modelBox, preset = 'front';
function pressed(button, on) {
  button.classList.toggle('active', on);
  button.setAttribute('aria-pressed', String(on));
}
function setPreset(name) {
  preset = name;
  document.querySelectorAll('[data-cam]').forEach(b => pressed(b, b.dataset.cam === name));
}
function fitKeyLightShadow(root) {
  keyLight.updateMatrixWorld();
  keyLight.target.updateMatrixWorld();
  keyLight.shadow.updateMatrices(keyLight);
  const c = keyLight.shadow.camera;
  // Box3.applyMatrix4 transforms all eight world corners.
  const { min, max } = new THREE.Box3().setFromObject(root).applyMatrix4(c.matrixWorldInverse);
  Object.assign(c, {left:min.x-.15, right:max.x+.15, bottom:min.y-.15, top:max.y+.15,
    near:Math.max(.01, -max.z-.5), far:-min.z+.5});
  c.updateProjectionMatrix();
}
function goPreset(name, instant = false) {
  if (!modelBox) return;
  if (!instant && name !== 'reset') {
    controls.autoRotate = false;
    pressed(btnAuto, false);
  }
  setPreset(name);
  let endTarget = new THREE.Vector3(0, 1.35, 0);
  let endPos = new THREE.Vector3(.06, 1.39, 1.05);
  if (name !== 'face') {
    endTarget = modelBox.getCenter(new THREE.Vector3());
    const dir = new THREE.Vector3(...directions[name]).normalize();
    const right = new THREE.Vector3().crossVectors(camera.up, dir).normalize();
    const up = new THREE.Vector3().crossVectors(dir, right);
    const tan = Math.tan(THREE.MathUtils.degToRad(camera.fov/2)) * .86;
    let distance = 0;
    // Fit actual vertices, including depth, to avoid empty corners of the AABB.
    const p = new THREE.Vector3();
    for (const mesh of allMeshes) {
      const pos = mesh.geometry.attributes.position;
      for (let i=0; i<pos.count; i++) {
        p.fromBufferAttribute(pos,i).applyMatrix4(mesh.matrixWorld).sub(endTarget);
        const width = controls.autoRotate ? Math.hypot(p.x,p.z) : Math.abs(p.dot(right));
        const depth = controls.autoRotate ? Math.hypot(p.x,p.z)*Math.hypot(dir.x,dir.z)+p.y*dir.y : p.dot(dir);
        distance = Math.max(distance, depth+Math.max(Math.abs(p.dot(up)),width/camera.aspect)/tan);
      }
    }
    controls.maxDistance = Math.max(8,distance*1.2);
    endPos = endTarget.clone().addScaledVector(dir,distance);
  }
  const from = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target));
  const to = new THREE.Spherical().setFromVector3(endPos.clone().sub(endTarget));
  to.theta -= Math.round((to.theta-from.theta)/(2*Math.PI))*2*Math.PI;
  camAnim = {from, to, startTarget:controls.target.clone(), endTarget, t:0, dur:.65};
  if (instant || reduced) {
    camera.position.copy(endPos);
    controls.target.copy(endTarget);
    camAnim = null;
    controls.update(0);
  }
}
controls.addEventListener('start', () => {
  camAnim = null;
  setPreset(null);
});

function applyLightMood(mood) {
  if (mood === 'studio') {
    hemiLight.color.setHex(0xfffaf7); hemiLight.groundColor.setHex(0x766866); hemiLight.intensity = .68;
    keyLight.color.setHex(0xfff5eb); keyLight.intensity = 1.65;
    fillLight.color.setHex(0xf2f3ff); fillLight.intensity = .72;
    rimLight.color.setHex(0xe3ddff); rimLight.intensity = .80;
    scene.environmentIntensity = .42;
    document.body.style.background = 'radial-gradient(circle at 50% 35%, #161d38 0%, #0b0e1a 58%, #070811 100%)';
  } else if (mood === 'gothic') {
    hemiLight.color.setHex(0x7060b8); hemiLight.groundColor.setHex(0x0b0816); hemiLight.intensity = 0.55;
    keyLight.color.setHex(0xffb4ca); keyLight.intensity = 1.85;
    fillLight.color.setHex(0x6d7cff); fillLight.intensity = 1.1;
    rimLight.color.setHex(0xff3864); rimLight.intensity = 2.0;
    scene.environmentIntensity = 0.45;
    document.body.style.background = 'radial-gradient(circle at 50% 38%, #201233 0%, #0b0716 62%, #05030a 100%)';
  } else if (mood === 'daylight') {
    hemiLight.color.setHex(0xffffff); hemiLight.groundColor.setHex(0x7d8094); hemiLight.intensity = 1.05;
    keyLight.color.setHex(0xfff4df); keyLight.intensity = 2.6;
    fillLight.color.setHex(0xd4e6ff); fillLight.intensity = 1.0;
    rimLight.color.setHex(0xffe9d2); rimLight.intensity = 0.9;
    scene.environmentIntensity = 0.9;
    document.body.style.background = 'radial-gradient(circle at 50% 30%, #3b4561 0%, #1d2233 65%, #111420 100%)';
  }
  document.querySelectorAll('[data-light]').forEach((b) => pressed(b, b.dataset.light === mood));
}

function setupLoadedModel(gltf) {
  rootGroup = gltf.scene;
  let tris = 0;
  let verts = 0;
  rootGroup.traverse((obj) => {
    if (obj.isMesh) {
      obj.castShadow = true;
      obj.receiveShadow = true;
      allMeshes.push(obj);
      if (/pedestal/i.test(obj.name)) pedestalMeshes.push(obj);
      const geo = obj.geometry;
      if (geo) {
        verts += geo.attributes.position ? geo.attributes.position.count : 0;
        tris += geo.index ? geo.index.count / 3 : (geo.attributes.position ? geo.attributes.position.count / 3 : 0);
      }
      if (obj.material) {
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        const maxAniso = renderer.capabilities.getMaxAnisotropy();
        mats.forEach((m) => {
          if (m.map) m.map.anisotropy = maxAniso;
          if (m.normalMap) m.normalMap.anisotropy = maxAniso;
          if (m.roughnessMap) m.roughnessMap.anisotropy = maxAniso;
          if (m.metalnessMap) m.metalnessMap.anisotropy = maxAniso;
        });
      }
    }
  });
  scene.add(rootGroup);
  modelBox = new THREE.Box3().setFromObject(rootGroup);
  fitKeyLightShadow(rootGroup);
  goPreset('front', true);
  statPoly.textContent = `${Math.round(tris).toLocaleString()} Tris · ${Math.round(verts).toLocaleString()} Verts`;
  loadingOverlay.classList.add('hidden');
}

const loader = new GLTFLoader();

const retry = document.getElementById('btn-retry');
async function loadFromBase64() {
  if (!window.KURONEKO_GLB_BASE64) {
    await new Promise((resolve,reject) => {
      const script = document.createElement('script');
      script.src = './assets/model-data.js?v=4.0';
      script.onload = () => { script.remove(); resolve(); };
      script.onerror = () => { script.remove(); reject(new Error('Offline asset unavailable')); };
      document.head.appendChild(script);
    });
  }
  if (!window.KURONEKO_GLB_BASE64) throw new Error('Missing model data');
  return base64ToArrayBuffer(window.KURONEKO_GLB_BASE64);
}
async function loadModel() {
  retry.hidden = true;
  loadingStatus.textContent = '正在载入精修模型与 PBR 材质…';
  try {
    if (location.protocol === 'file:') {
      glbArrayBuffer = await loadFromBase64();
    } else {
      try {
        const response = await fetch('./assets/kuroneko_refined.glb?v=4.0');
        if (!response.ok) throw new Error('HTTP ' + response.status);
        glbArrayBuffer = await response.arrayBuffer();
      } catch {
        glbArrayBuffer = await loadFromBase64();
      }
    }
    const gltf = await loader.parseAsync(glbArrayBuffer, '');
    window.KURONEKO_GLB_BASE64 = null;
    setupLoadedModel(gltf);
  } catch (error) {
    console.error(error);
    glbArrayBuffer = window.KURONEKO_GLB_BASE64 = null;
    loadingStatus.textContent = '模型加载或解析失败，请检查网络或本地模型文件。';
    retry.hidden = false;
    retry.focus();
  }
}
retry.addEventListener('click',loadModel);

// UI Bindings
document.querySelectorAll('[data-cam]').forEach((btn) => {
  btn.addEventListener('click', () => goPreset(btn.dataset.cam));
});
document.querySelectorAll('[data-light]').forEach((btn) => {
  btn.addEventListener('click', () => applyLightMood(btn.dataset.light));
});

const exposureSlider = document.getElementById('exposure-slider');
const exposureVal = document.getElementById('exposure-val');
exposureSlider.addEventListener('input', () => {
  const v = parseFloat(exposureSlider.value);
  renderer.toneMappingExposure = v;
  exposureVal.textContent = v.toFixed(2);
});

const btnAuto = document.getElementById('btn-autorotate');
btnAuto.addEventListener('click', () => {
  controls.autoRotate = !controls.autoRotate;
  pressed(btnAuto, controls.autoRotate);
});

const btnPed = document.getElementById('btn-pedestal');
btnPed.addEventListener('click', () => {
  const next = !btnPed.classList.contains('active');
  pressed(btnPed, next);
  ground.position.y = next ? -.1101 : -.0005;
  pedestalMeshes.forEach((m) => { m.visible = next; });
});

const btnWire = document.getElementById('btn-wireframe');
btnWire.addEventListener('click', () => {
  const next = !btnWire.classList.contains('active');
  pressed(btnWire, next);
  allMeshes.forEach((obj) => {
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    mats.forEach((m) => { if (m) m.wireframe = next; });
  });
});

const btnPart = document.getElementById('btn-particles');
btnPart.addEventListener('click', () => {
  const next = !btnPart.classList.contains('active');
  pressed(btnPart, next);
  particles.visible = next;
});

const refDrawer = document.getElementById('ref-drawer');
const refs = document.getElementById('btn-refs');
const closeRefs = document.getElementById('btn-close-refs');
function drawer(open) {
  refs.setAttribute('aria-expanded', String(open));
  refDrawer.classList.toggle('open', open);
  refDrawer.inert = !open;
  refDrawer.setAttribute('aria-hidden', String(!open));
  (open ? closeRefs : refs).focus();
}
refs.addEventListener('click', () => drawer(refDrawer.inert));
closeRefs.addEventListener('click', () => drawer(false));
document.addEventListener('keydown', e => {
  if (e.key === 'Escape' && !refDrawer.inert) drawer(false);
});

document.getElementById('btn-download').addEventListener('click', () => {
  if (!glbArrayBuffer) return;
  const blob = new Blob([glbArrayBuffer], { type: 'model/gltf-binary' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'kuroneko_refined.glb';
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

function resize() {
  const w = wrap.clientWidth, h = Math.max(1, wrap.clientHeight);
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, innerWidth <= 720 ? 1.5 : 2));
  renderer.setSize(w,h);
  camera.aspect = w/h;
  camera.updateProjectionMatrix();
  if (preset) goPreset(preset,true);
}
window.addEventListener('resize',resize);
let frame, last;
function animate(now) {
  frame = requestAnimationFrame(animate);
  const dt = last === undefined ? 0 : Math.min(.05, (now-last)/1000);
  last = now;
  if (camAnim) {
    camAnim.t += dt / camAnim.dur;
    const u = Math.min(camAnim.t, 1);
    const ease = 1 - Math.pow(1 - u, 3);
    const {from, to} = camAnim;
    controls.target.lerpVectors(camAnim.startTarget, camAnim.endTarget, ease);
    const mix = key => THREE.MathUtils.lerp(from[key],to[key],ease);
    camera.position.setFromSphericalCoords(mix('radius'),mix('phi'),mix('theta')).add(controls.target);
    if (u >= 1) camAnim = null;
  }
  particles.rotation.y += dt * 0.04;
  controls.update(dt);
  renderer.render(scene, camera);
}
function visibility() {
  cancelAnimationFrame(frame);
  last = undefined;
  if (!document.hidden) frame = requestAnimationFrame(animate);
}
document.addEventListener('visibilitychange', visibility);
window.addEventListener('pagehide', e => {
  cancelAnimationFrame(frame);
  if (e.persisted) return;
  document.removeEventListener('visibilitychange',visibility);
  const resources = new Set();
  scene.traverse(o => {
    if (o.geometry) resources.add(o.geometry);
    for (const m of [o.material].flat()) if (m) {
      resources.add(m);
      for (const t of Object.values(m)) if (t?.isTexture) resources.add(t);
    }
  });
  resources.forEach(r => r.dispose());
  keyLight.shadow.dispose();
  controls.dispose();
  envRenderTarget.dispose();
  renderer.dispose();
});
window.addEventListener('pageshow', visibility);
pressed(btnAuto,controls.autoRotate);
particles.visible = !reduced;
pressed(btnPart,particles.visible);
applyLightMood('studio');
resize();
visibility();
loadModel();
