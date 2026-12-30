import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';

const wrap = document.getElementById('canvas-wrap');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingStatus = document.getElementById('loading-status');
const statPoly = document.getElementById('stat-poly');

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.96;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
wrap.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const pmrem = new THREE.PMREMGenerator(renderer);
const envTex = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
scene.environment = envTex;
scene.environmentIntensity = 0.45;

const camera = new THREE.PerspectiveCamera(34, window.innerWidth / window.innerHeight, 0.05, 40);
camera.position.set(0.0, 1.05, 3.35);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.minDistance = 0.55;
controls.maxDistance = 8.0;
controls.target.set(0, 0.78, 0);
controls.autoRotate = true;
controls.autoRotateSpeed = 0.85;

// Studio lights
const hemiLight = new THREE.HemisphereLight(0xf3f4ff, 0x1b1d36, 0.92);
const keyLight = new THREE.DirectionalLight(0xfff6ee, 1.65);
keyLight.position.set(2.4, 4.2, 3.2);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.bias = -0.0004;
keyLight.shadow.normalBias = 0.02;

const fillLight = new THREE.DirectionalLight(0xc8d4ff, 0.90);
fillLight.position.set(-2.8, 2.2, 1.8);

const rimLight = new THREE.DirectionalLight(0xcbb0ff, 1.05);
rimLight.position.set(-1.4, 2.8, -3.2);

scene.add(hemiLight, keyLight, fillLight, rimLight);

// Soft ground contact plane
const groundGeo = new THREE.CircleGeometry(3.2, 64);
const groundMat = new THREE.ShadowMaterial({ opacity: 0.36 });
const ground = new THREE.Mesh(groundGeo, groundMat);
ground.rotation.x = -Math.PI / 2;
ground.position.y = -0.112;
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

const CAMERA_PRESETS = {
  front: { pos: [0.0, 0.92, 3.25], target: [0.0, 0.76, 0.0] },
  threeQuarter: { pos: [1.95, 1.15, 2.55], target: [0.0, 0.76, 0.0] },
  left: { pos: [-3.1, 0.95, 0.2], target: [0.0, 0.76, 0.0] },
  back: { pos: [0.15, 1.0, -3.2], target: [0.0, 0.76, 0.0] },
  face: { pos: [0.08, 1.38, 1.08], target: [0.0, 1.32, 0.0] },
  reset: { pos: [0.0, 1.05, 3.35], target: [0.0, 0.78, 0.0] },
};

function goPreset(name) {
  const p = CAMERA_PRESETS[name];
  if (!p) return;
  camAnim = {
    startPos: camera.position.clone(),
    endPos: new THREE.Vector3(...p.pos),
    startTarget: controls.target.clone(),
    endTarget: new THREE.Vector3(...p.target),
    t: 0,
    dur: 0.65,
  };
  document.querySelectorAll('[data-cam]').forEach((b) => b.classList.toggle('active', b.dataset.cam === name));
}

function applyLightMood(mood) {
  if (mood === 'studio') {
    hemiLight.color.setHex(0xf3f4ff); hemiLight.groundColor.setHex(0x1b1d36); hemiLight.intensity = 0.92;
    keyLight.color.setHex(0xfff6ee); keyLight.intensity = 1.65;
    fillLight.color.setHex(0xc8d4ff); fillLight.intensity = 0.90;
    rimLight.color.setHex(0xcbb0ff); rimLight.intensity = 1.05;
    scene.environmentIntensity = 0.45;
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
  document.querySelectorAll('[data-light]').forEach((b) => b.classList.toggle('active', b.dataset.light === mood));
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
  statPoly.textContent = `${Math.round(tris).toLocaleString()} Tris · ${Math.round(verts).toLocaleString()} Verts`;
  loadingOverlay.classList.add('hidden');
}

const loader = new GLTFLoader();

function loadFromBase64() {
  if (!window.KURONEKO_GLB_BASE64) {
    loadingStatus.textContent = '未找到 model-data.js 模型数据';
    return;
  }
  loadingStatus.textContent = '正在解码离线 3D 模型…';
  glbArrayBuffer = base64ToArrayBuffer(window.KURONEKO_GLB_BASE64);
  loader.parse(
    glbArrayBuffer,
    '',
    (gltf) => setupLoadedModel(gltf),
    (err) => {
      console.error('GLB parse failed:', err);
      loadingStatus.textContent = '模型解析失败，请检查控制台';
    }
  );
}

if (location.protocol === 'file:') {
  loadFromBase64();
} else {
  fetch('./assets/kuroneko_refined.glb?v=3.0')
    .then((r) => (r.ok ? r.arrayBuffer() : Promise.reject(new Error('HTTP ' + r.status))))
    .then((buf) => {
      glbArrayBuffer = buf;
      loader.parse(buf, '', (gltf) => setupLoadedModel(gltf), (err) => {
        console.warn('HTTP GLB parse failed, fallback to base64:', err);
        loadFromBase64();
      });
    })
    .catch(() => loadFromBase64());
}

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
  btnAuto.classList.toggle('active', controls.autoRotate);
});

const btnPed = document.getElementById('btn-pedestal');
btnPed.addEventListener('click', () => {
  const next = !btnPed.classList.contains('active');
  btnPed.classList.toggle('active', next);
  pedestalMeshes.forEach((m) => { m.visible = next; });
});

const btnWire = document.getElementById('btn-wireframe');
btnWire.addEventListener('click', () => {
  const next = !btnWire.classList.contains('active');
  btnWire.classList.toggle('active', next);
  allMeshes.forEach((obj) => {
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    mats.forEach((m) => { if (m) m.wireframe = next; });
  });
});

const btnPart = document.getElementById('btn-particles');
btnPart.addEventListener('click', () => {
  const next = !btnPart.classList.contains('active');
  btnPart.classList.toggle('active', next);
  particles.visible = next;
});

const refDrawer = document.getElementById('ref-drawer');
document.getElementById('btn-refs').addEventListener('click', () => {
  const open = refDrawer.classList.toggle('open');
  refDrawer.setAttribute('aria-hidden', String(!open));
});
document.getElementById('btn-close-refs').addEventListener('click', () => {
  refDrawer.classList.remove('open');
  refDrawer.setAttribute('aria-hidden', 'true');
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

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

const clock = new THREE.Clock();
function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);
  if (camAnim) {
    camAnim.t += dt / camAnim.dur;
    const u = Math.min(camAnim.t, 1);
    const ease = 1 - Math.pow(1 - u, 3);
    camera.position.lerpVectors(camAnim.startPos, camAnim.endPos, ease);
    controls.target.lerpVectors(camAnim.startTarget, camAnim.endTarget, ease);
    if (u >= 1) camAnim = null;
  }
  particles.rotation.y += dt * 0.04;
  controls.update();
  renderer.render(scene, camera);
}
animate();
