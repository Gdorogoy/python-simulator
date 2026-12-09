// Three.js 3D Tactical C2 Scene: RTS MapControls, Base + Perimeter Sensors + Drones + Threats,
// POV/Chase switching, and single-context scissored multi-view PiP rendering with 2D AR HUD overlays.
import * as THREE from 'three';
import { MapControls } from 'three/addons/controls/MapControls.js';

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);

const DEG2RAD = Math.PI / 180;
const UP = new THREE.Vector3(0, 0, 1);

const COLOR_BG = 0x070b12;
const COLOR_BASE = 0x38bdf8;
const COLOR_CAM_SCAN = 0x38bdf8;
const COLOR_CAM_T2_SCAN = 0xa855f7;
const COLOR_CAM_TRACK = 0xf59e0b;
const COLOR_DRONE_READY = 0x34d399;
const COLOR_DRONE_PATROL = 0x38bdf8;
const COLOR_DRONE_INTERCEPT = 0xf97316;
const COLOR_DRONE_RTB = 0xa78bfa;
const COLOR_THREAT = 0xff4d5e;

const HOME_POS = new THREE.Vector3(-210, -240, 210);
const HOME_TARGET = new THREE.Vector3(0, 120, 15);

export function forwardFromYawPitch(yawDeg, pitchDeg, out = new THREE.Vector3()) {
  const y = yawDeg * DEG2RAD;
  const p = pitchDeg * DEG2RAD;
  const cp = Math.cos(p);
  return out.set(cp * Math.cos(y), cp * Math.sin(y), Math.sin(p)).normalize();
}

function makeCircleLine(radius, color, opacity = 0.35, segments = 96) {
  const pts = [];
  for (let i = 0; i <= segments; i++) {
    const a = (i / segments) * Math.PI * 2;
    pts.push(new THREE.Vector3(Math.cos(a) * radius, Math.sin(a) * radius, 0.25));
  }
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  return new THREE.Line(geo, new THREE.LineBasicMaterial({ color, transparent: true, opacity }));
}

function makeFovFrustum(fovDeg, rangeM, aspect = 1.35, maxVisualLen = 300) {
  const len = Math.min(rangeM, maxVisualLen);
  const halfV = Math.tan((fovDeg * 0.5) * DEG2RAD) * len;
  const halfH = halfV * aspect;

  // Local frame: +X forward, +Y left, +Z up
  const verts = new Float32Array([
    0, 0, 0,
    len, halfH, halfV,
    len, -halfH, halfV,
    len, -halfH, -halfV,
    len, halfH, -halfV,
  ]);
  const indices = [
    0, 1, 2,
    0, 2, 3,
    0, 3, 4,
    0, 4, 1,
  ];
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
  geo.setIndex(indices);
  geo.computeVertexNormals();

  const fillMat = new THREE.MeshBasicMaterial({
    color: COLOR_CAM_SCAN,
    transparent: true,
    opacity: 0.11,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const mesh = new THREE.Mesh(geo, fillMat);

  const edgePts = [
    0, 0, 0, len, halfH, halfV,
    0, 0, 0, len, -halfH, halfV,
    0, 0, 0, len, -halfH, -halfV,
    0, 0, 0, len, halfH, -halfV,
    len, halfH, halfV, len, -halfH, halfV,
    len, -halfH, halfV, len, -halfH, -halfV,
    len, -halfH, -halfV, len, halfH, -halfV,
    len, halfH, -halfV, len, halfH, halfV,
  ];
  const edgeGeo = new THREE.BufferGeometry();
  edgeGeo.setAttribute('position', new THREE.Float32BufferAttribute(edgePts, 3));
  const edgeMat = new THREE.LineBasicMaterial({
    color: COLOR_CAM_SCAN,
    transparent: true,
    opacity: 0.42,
  });
  const edges = new THREE.LineSegments(edgeGeo, edgeMat);

  const group = new THREE.Group();
  group.add(mesh, edges);
  return { group, fillMat, edgeMat };
}

function droneStatusColor(status) {
  if (status === 'intercepting') return COLOR_DRONE_INTERCEPT;
  if (status === 'patrol') return COLOR_DRONE_PATROL;
  if (status === 'rtb') return COLOR_DRONE_RTB;
  return COLOR_DRONE_READY;
}

export class LatticeScene {
  constructor(canvas, { mainHudCanvas = null, onSelect = null } = {}) {
    this.canvas = canvas;
    this.mainHudCanvas = mainHudCanvas;
    this.onSelect = onSelect;

    this.snapshot = null;
    this.entityMap = new Map();
    this.entityMeshes = new Map();
    this.linkLines = [];
    this.pinnedSlots = [];

    this.viewMode = 'rts';
    this.targetId = 'base-01';
    this.selectedId = 'base-01';

    this._keys = new Set();
    this._pointerDownPos = null;
    this._raycaster = new THREE.Raycaster();
    this._tmpVec = new THREE.Vector3();
    this._tmpFwd = new THREE.Vector3();
    this._tmpRight = new THREE.Vector3();
    this._tmpTarget = new THREE.Vector3();
    this._lastTime = performance.now();
    this._disposed = false;

    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(COLOR_BG, 1);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(COLOR_BG);
    this.scene.fog = new THREE.FogExp2(COLOR_BG, 0.00055);

    this.mainCamera = new THREE.PerspectiveCamera(52, 1, 0.5, 4500);
    this.mainCamera.position.copy(HOME_POS);
    this.pipCamera = new THREE.PerspectiveCamera(55, 1.5, 0.5, 3000);

    this.controls = new MapControls(this.mainCamera, canvas);
    this.controls.target.copy(HOME_TARGET);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.1;
    this.controls.screenSpacePanning = false;
    this.controls.minDistance = 18;
    this.controls.maxDistance = 1400;
    this.controls.maxPolarAngle = Math.PI * 0.47;
    this.controls.update();

    this.scene.add(new THREE.HemisphereLight(0xbbe0ff, 0x101828, 1.45));
    const sun = new THREE.DirectionalLight(0xffffff, 1.4);
    sun.position.set(180, -140, 320);
    this.scene.add(sun);

    this.envGroup = new THREE.Group();
    this.dynamicGroup = new THREE.Group();
    this.linksGroup = new THREE.Group();
    this.scene.add(this.envGroup, this.dynamicGroup, this.linksGroup);

    this._buildEnvironment([150, 350, 600], 1600);
    this._buildSelectionRing();
    this._bindEvents();

    this._rafId = requestAnimationFrame((now) => this._frame(now));
  }

  _buildEnvironment(rings, terrainSize) {
    while (this.envGroup.children.length > 0) {
      this.envGroup.remove(this.envGroup.children[0]);
    }

    // Tactical terrain mesh: flat inside r <= 185m so base + perimeter towers sit flush at z=0
    const geo = new THREE.PlaneGeometry(terrainSize, terrainSize, 64, 64);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const x = pos.getX(i);
      const y = pos.getY(i);
      const r = Math.hypot(x, y);
      if (r > 185) {
        const t = Math.min(1, (r - 185) / 260);
        const h = (
          Math.sin(x * 0.008) * Math.cos(y * 0.008) * 28 +
          Math.sin((x + y) * 0.015) * 12 +
          18
        ) * t;
        pos.setZ(i, Math.max(0, h));
      } else {
        pos.setZ(i, 0);
      }
    }
    geo.computeVertexNormals();

    const terrainMat = new THREE.MeshStandardMaterial({
      color: 0x0d1522,
      roughness: 0.92,
      metalness: 0.1,
      flatShading: true,
    });
    const terrain = new THREE.Mesh(geo, terrainMat);
    this.envGroup.add(terrain);

    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x1e334d,
      wireframe: true,
      transparent: true,
      opacity: 0.22,
    });
    const wire = new THREE.Mesh(geo, wireMat);
    wire.position.z = 0.08;
    this.envGroup.add(wire);

    const grid = new THREE.GridHelper(terrainSize, 40, 0x26415e, 0x152336);
    grid.rotation.x = Math.PI / 2;
    grid.position.z = 0.12;
    this.envGroup.add(grid);

    for (const r of rings) {
      this.envGroup.add(makeCircleLine(r, 0x38bdf8, 0.26));
    }

    // Subtle cardinal axis ticks
    const axisMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.22 });
    const axisGeo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-640, 0, 0.2), new THREE.Vector3(640, 0, 0.2),
      new THREE.Vector3(0, -640, 0.2), new THREE.Vector3(0, 640, 0.2),
    ]);
    this.envGroup.add(new THREE.LineSegments(axisGeo, axisMat));
  }

  _buildSelectionRing() {
    this.selectionRing = makeCircleLine(8, 0xfef08a, 0.9, 48);
    this.selectionRing.visible = false;
    this.scene.add(this.selectionRing);
  }

  _bindEvents() {
    this._onPointerDown = (e) => {
      this._pointerDownPos = { x: e.clientX, y: e.clientY };
    };
    this._onPointerUp = (e) => {
      if (!this._pointerDownPos) return;
      const dist = Math.hypot(e.clientX - this._pointerDownPos.x, e.clientY - this._pointerDownPos.y);
      this._pointerDownPos = null;
      if (dist > 6) return;
      this._pickEntityAt(e.clientX, e.clientY);
    };
    this._onKeyDown = (e) => {
      const tag = (e.target && e.target.tagName) || '';
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return;
      const k = e.key.toLowerCase();
      this._keys.add(k);
      if (k === 'h') {
        this.resetHomeCamera();
      }
    };
    this._onKeyUp = (e) => {
      this._keys.delete(e.key.toLowerCase());
    };

    this.canvas.addEventListener('pointerdown', this._onPointerDown);
    this.canvas.addEventListener('pointerup', this._onPointerUp);
    window.addEventListener('keydown', this._onKeyDown);
    window.addEventListener('keyup', this._onKeyUp);
  }

  _pickEntityAt(clientX, clientY) {
    const rect = this.canvas.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const ndc = new THREE.Vector2(
      ((clientX - rect.left) / rect.width) * 2 - 1,
      -((clientY - rect.top) / rect.height) * 2 + 1,
    );
    this._raycaster.setFromCamera(ndc, this.mainCamera);
    const pickTargets = [];
    for (const [id, entry] of this.entityMeshes.entries()) {
      if (entry.pickMesh) {
        entry.pickMesh.userData.entityId = id;
        pickTargets.push(entry.pickMesh);
      }
    }
    const hits = this._raycaster.intersectObjects(pickTargets, true);
    if (hits.length > 0) {
      let obj = hits[0].object;
      while (obj && !obj.userData.entityId) obj = obj.parent;
      if (obj && obj.userData.entityId && this.onSelect) {
        this.onSelect(obj.userData.entityId);
      }
    }
  }

  // ------------------------------------------------------------------ public API
  resetHomeCamera() {
    this.viewMode = 'rts';
    this.controls.enabled = true;
    this.mainCamera.position.copy(HOME_POS);
    this.controls.target.copy(HOME_TARGET);
    this.controls.update();
  }

  setViewMode(mode, targetId) {
    this.viewMode = mode || 'rts';
    if (targetId) this.targetId = targetId;
    this.controls.enabled = this.viewMode === 'rts';
  }

  setSelected(entityId) {
    this.selectedId = entityId;
  }

  setPinnedSlots(slots) {
    this.pinnedSlots = slots || [];
  }

  updateWorld(snapshot) {
    if (!snapshot) return;
    this.snapshot = snapshot;
    this.entityMap.clear();
    const seenIds = new Set();

    for (const ent of snapshot.entities || []) {
      this.entityMap.set(ent.id, ent);
      seenIds.add(ent.id);
      this._upsertEntityMesh(ent);
    }

    for (const [id, entry] of this.entityMeshes.entries()) {
      if (!seenIds.has(id)) {
        this.dynamicGroup.remove(entry.root);
        if (entry.trailLine) this.dynamicGroup.remove(entry.trailLine);
        this.entityMeshes.delete(id);
      }
    }

    this._rebuildLinks(snapshot.entities || []);
  }

  // ------------------------------------------------------------------ entity mesh builders
  _upsertEntityMesh(ent) {
    let entry = this.entityMeshes.get(ent.id);
    if (!entry) {
      if (ent.kind === 'base') entry = this._createBaseMesh(ent);
      else if (ent.kind === 'camera') entry = this._createCameraMesh(ent);
      else if (ent.kind === 'drone') entry = this._createDroneMesh(ent);
      else entry = this._createThreatMesh(ent);
      this.entityMeshes.set(ent.id, entry);
      this.dynamicGroup.add(entry.root);
      if (entry.trailLine) this.dynamicGroup.add(entry.trailLine);
    }
    this._syncEntityMesh(entry, ent);
  }

  _createBaseMesh(ent) {
    const root = new THREE.Group();
    const padMat = new THREE.MeshStandardMaterial({ color: 0x1b2838, metalness: 0.5, roughness: 0.4 });
    const core = new THREE.Mesh(new THREE.CylinderGeometry(12, 15, 4.5, 8), padMat);
    core.rotation.x = Math.PI / 2;
    core.position.z = 2.25;

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(15.5, 17.5, 32),
      new THREE.MeshBasicMaterial({ color: COLOR_BASE, side: THREE.DoubleSide, transparent: true, opacity: 0.75 }),
    );
    ring.position.z = 0.35;

    const h = (ent.meta && ent.meta.tower_height_m) || 18;
    const mast = new THREE.Mesh(
      new THREE.CylinderGeometry(0.6, 1.1, h, 8),
      new THREE.MeshStandardMaterial({ color: 0x3b4d63, metalness: 0.6, roughness: 0.3 }),
    );
    mast.rotation.x = Math.PI / 2;
    mast.position.z = h / 2;

    const radar = new THREE.Mesh(
      new THREE.BoxGeometry(7.5, 0.9, 1.2),
      new THREE.MeshBasicMaterial({ color: COLOR_BASE }),
    );
    radar.position.z = h + 0.8;

    const hitSphere = new THREE.Mesh(
      new THREE.SphereGeometry(18, 10, 10),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    hitSphere.position.z = 8;

    root.add(core, ring, mast, radar, hitSphere);
    return { root, radar, pickMesh: hitSphere };
  }

  _createCameraMesh(ent) {
    const root = new THREE.Group();
    const mastH = ent.pos[2] || 16;
    const isTier2 = ent.meta && ent.meta.tier === 'tier2';
    const scanColor = isTier2 ? COLOR_CAM_T2_SCAN : COLOR_CAM_SCAN;

    if (isTier2) {
      // Co-located upper PTZ collar on the same tower
      const collar = new THREE.Mesh(
        new THREE.CylinderGeometry(0.32, 0.42, 2.2, 8),
        new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.6, roughness: 0.3 }),
      );
      collar.rotation.x = Math.PI / 2;
      collar.position.z = mastH - 1.1;
      root.add(collar);
    } else {
      const mast = new THREE.Mesh(
        new THREE.CylinderGeometry(0.45, 0.8, mastH, 8),
        new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.5, roughness: 0.4 }),
      );
      mast.rotation.x = Math.PI / 2;
      mast.position.z = mastH / 2;

      const baseRing = makeCircleLine(3.2, COLOR_CAM_SCAN, 0.55, 24);
      baseRing.position.z = 0.3;
      root.add(mast, baseRing);
    }

    const gimbal = new THREE.Group();
    gimbal.position.z = mastH;

    const headMat = new THREE.MeshStandardMaterial({ color: scanColor, emissive: isTier2 ? 0x3b0764 : 0x0b3b52 });
    const head = isTier2
      ? new THREE.Mesh(new THREE.CylinderGeometry(0.65, 0.85, 2.8, 10), headMat)
      : new THREE.Mesh(new THREE.BoxGeometry(2.2, 1.6, 1.4), headMat);
    if (isTier2) head.rotation.z = -Math.PI / 2;

    const frustum = makeFovFrustum(
      ent.meta.fov_deg || (isTier2 ? 14 : 53),
      ent.meta.range_m || 900,
      1.35,
      isTier2 ? 380 : 300,
    );
    gimbal.add(head, frustum.group);

    const hitSphere = new THREE.Mesh(
      new THREE.SphereGeometry(isTier2 ? 4.5 : 7.5, 8, 8),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    hitSphere.position.z = mastH;

    root.add(gimbal, hitSphere);
    return { root, gimbal, headMat, frustum, isTier2, pickMesh: hitSphere };
  }

  _createDroneMesh(ent) {
    const root = new THREE.Group();
    const bodyGroup = new THREE.Group();

    const bodyMat = new THREE.MeshStandardMaterial({ color: COLOR_DRONE_READY, metalness: 0.3, roughness: 0.4 });
    const hull = new THREE.Mesh(new THREE.BoxGeometry(2.2, 1.3, 0.65), bodyMat);
    const armMat = new THREE.MeshStandardMaterial({ color: 0x1e293b });
    for (const sign of [1, -1]) {
      const arm = new THREE.Mesh(new THREE.BoxGeometry(4.4, 0.25, 0.18), armMat);
      arm.rotation.z = sign * (Math.PI / 4);
      bodyGroup.add(arm);
    }

    const rotors = [];
    for (const [sx, sy] of [[1, 1], [-1, 1], [-1, -1], [1, -1]]) {
      const r = new THREE.Mesh(
        new THREE.CylinderGeometry(0.95, 0.95, 0.08, 12),
        new THREE.MeshBasicMaterial({ color: 0x93c5fd, transparent: true, opacity: 0.55 }),
      );
      r.rotation.x = Math.PI / 2;
      r.position.set(sx * 1.55, sy * 1.55, 0.28);
      bodyGroup.add(r);
      rotors.push(r);
    }

    const nose = new THREE.Mesh(
      new THREE.ConeGeometry(0.42, 1.1, 8),
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
    );
    nose.rotation.z = -Math.PI / 2;
    nose.position.set(1.5, 0, 0);
    bodyGroup.add(hull, nose);

    const haloMat = new THREE.MeshBasicMaterial({ color: COLOR_DRONE_READY, side: THREE.DoubleSide, transparent: true, opacity: 0.7 });
    const halo = new THREE.Mesh(new THREE.RingGeometry(2.4, 2.9, 24), haloMat);

    // Pad marker on ground
    const padPos = (ent.meta && ent.meta.pad_pos) || [0, 0, 0];
    const padMarker = makeCircleLine(3.5, 0x34d399, 0.35, 24);
    padMarker.position.set(padPos[0], padPos[1], 0.25);
    this.envGroup.add(padMarker);

    const hitSphere = new THREE.Mesh(
      new THREE.SphereGeometry(5.5, 8, 8),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    root.add(bodyGroup, halo, hitSphere);

    const trailGeo = new THREE.BufferGeometry();
    const trailMat = new THREE.LineBasicMaterial({ color: COLOR_DRONE_READY, transparent: true, opacity: 0.6 });
    const trailLine = new THREE.Line(trailGeo, trailMat);
    trailLine.frustumCulled = false;

    return { root, bodyGroup, bodyMat, haloMat, rotors, trailLine, trailMat, pickMesh: hitSphere };
  }

  _createThreatMesh(ent) {
    const root = new THREE.Group();
    const bodyGroup = new THREE.Group();
    const isWing = ent.meta && ent.meta.threat_class === 'fixed_wing';

    const bodyMat = new THREE.MeshStandardMaterial({
      color: COLOR_THREAT,
      emissive: 0x7f1d1d,
      roughness: 0.4,
    });

    if (isWing) {
      const wing = new THREE.Mesh(new THREE.ConeGeometry(2.2, 4.2, 3), bodyMat);
      wing.rotation.z = -Math.PI / 2;
      wing.scale.set(1, 0.25, 1.3);
      bodyGroup.add(wing);
    } else {
      const core = new THREE.Mesh(new THREE.OctahedronGeometry(1.4, 0), bodyMat);
      bodyGroup.add(core);
    }

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(2.8, 3.5, 24),
      new THREE.MeshBasicMaterial({ color: COLOR_THREAT, side: THREE.DoubleSide, transparent: true, opacity: 0.85 }),
    );

    const hitSphere = new THREE.Mesh(
      new THREE.SphereGeometry(6.5, 8, 8),
      new THREE.MeshBasicMaterial({ visible: false }),
    );
    root.add(bodyGroup, ring, hitSphere);

    const trailGeo = new THREE.BufferGeometry();
    const trailMat = new THREE.LineBasicMaterial({ color: COLOR_THREAT, transparent: true, opacity: 0.55 });
    const trailLine = new THREE.Line(trailGeo, trailMat);
    trailLine.frustumCulled = false;

    return { root, bodyGroup, ring, trailLine, pickMesh: hitSphere };
  }

  _syncEntityMesh(entry, ent) {
    const [x, y, z] = ent.pos;
    if (ent.kind === 'camera') {
      entry.root.position.set(x, y, 0);
      entry.gimbal.rotation.order = 'ZYX';
      entry.gimbal.rotation.set(0, -ent.pitch_deg * DEG2RAD, ent.yaw_deg * DEG2RAD);
      const tracking = ent.meta.detecting_ids && ent.meta.detecting_ids.length > 0;
      const scanCol = entry.isTier2 ? COLOR_CAM_T2_SCAN : COLOR_CAM_SCAN;
      const col = tracking ? COLOR_CAM_TRACK : scanCol;
      entry.headMat.color.setHex(col);
      entry.frustum.fillMat.color.setHex(col);
      entry.frustum.fillMat.opacity = tracking ? 0.18 : (entry.isTier2 ? 0.11 : 0.08);
      entry.frustum.edgeMat.color.setHex(col);
      entry.frustum.edgeMat.opacity = tracking ? 0.78 : (entry.isTier2 ? 0.45 : 0.32);
      return;
    }

    if (ent.kind === 'base') {
      entry.root.position.set(x, y, z);
      return;
    }

    entry.root.position.set(x, y, z);
    if (entry.bodyGroup) {
      entry.bodyGroup.rotation.order = 'ZYX';
      entry.bodyGroup.rotation.set(
        (ent.roll_deg || 0) * DEG2RAD,
        -(ent.pitch_deg || 0) * DEG2RAD,
        (ent.yaw_deg || 0) * DEG2RAD,
      );
    }

    if (ent.kind === 'drone') {
      const col = droneStatusColor(ent.status);
      entry.bodyMat.color.setHex(col);
      entry.haloMat.color.setHex(col);
      entry.trailMat.color.setHex(col);
    }

    if (entry.trailLine && ent.meta && Array.isArray(ent.meta.trail)) {
      const pts = ent.meta.trail.map((p) => new THREE.Vector3(p[0], p[1], p[2]));
      if (pts.length > 0) pts.push(new THREE.Vector3(x, y, z));
      entry.trailLine.geometry.dispose();
      entry.trailLine.geometry = new THREE.BufferGeometry().setFromPoints(pts);
    }
  }

  _rebuildLinks(entities) {
    while (this.linksGroup.children.length > 0) {
      const child = this.linksGroup.children[0];
      this.linksGroup.remove(child);
      if (child.geometry) child.geometry.dispose();
    }

    const byId = new Map(entities.map((e) => [e.id, e]));
    const base = byId.get('base-01');
    const linkedStations = new Set();
    const tier1Cams = [];

    for (const ent of entities) {
      if (ent.kind === 'camera' && base) {
        const station = (ent.meta && ent.meta.station) || ent.id;
        if (!linkedStations.has(station)) {
          linkedStations.add(station);
          this._addLinkLine(base.pos, ent.pos, 0x1d4ed8, 0.45, [0, 0, 12], [0, 0, -ent.pos[2]]);
        }
        if (ent.meta && ent.meta.tier === 'tier1') tier1Cams.push(ent);
        for (const tid of ent.meta.detecting_ids || []) {
          const threat = byId.get(tid);
          if (threat) this._addLinkLine(ent.pos, threat.pos, COLOR_CAM_TRACK, 0.75);
        }
      } else if (ent.kind === 'drone') {
        if (base) this._addLinkLine(base.pos, ent.pos, 0x10b981, 0.25, [0, 0, 16], [0, 0, 0]);
        const tid = ent.meta.assigned_threat_id;
        if (tid && byId.get(tid)) {
          this._addLinkLine(ent.pos, byId.get(tid).pos, COLOR_DRONE_INTERCEPT, 0.9);
        }
      }
    }

    // Draw the 150m stereo baseline connecting Tier 1 stations
    if (tier1Cams.length >= 2) {
      this._addLinkLine(tier1Cams[0].pos, tier1Cams[1].pos, 0x38bdf8, 0.35, [0, 0, -tier1Cams[0].pos[2] + 0.5], [0, 0, -tier1Cams[1].pos[2] + 0.5]);
    }
  }

  _addLinkLine(a, b, color, opacity, offsetA = [0, 0, 0], offsetB = [0, 0, 0]) {
    const geo = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(a[0] + offsetA[0], a[1] + offsetA[1], a[2] + offsetA[2]),
      new THREE.Vector3(b[0] + offsetB[0], b[1] + offsetB[1], b[2] + offsetB[2]),
    ]);
    const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity });
    this.linksGroup.add(new THREE.Line(geo, mat));
  }

  // ------------------------------------------------------------------ camera & POV math
  _poseCameraFromEntity(cam, ent, aspect) {
    const [x, y, z] = ent.pos;
    const fwd = forwardFromYawPitch(ent.yaw_deg || 0, ent.pitch_deg || 0, this._tmpFwd);
    const offset = ent.kind === 'drone' ? 1.7 : ent.kind === 'camera' ? 1.5 : 2.5;
    cam.position.set(x + fwd.x * offset, y + fwd.y * offset, z + fwd.z * offset + (ent.kind === 'base' ? 18 : 0.2));
    cam.fov = (ent.meta && ent.meta.fov_deg) || 60;
    cam.aspect = aspect;
    cam.up.copy(UP);
    this._tmpTarget.copy(cam.position).addScaledVector(fwd, 50);
    cam.lookAt(this._tmpTarget);
    cam.updateProjectionMatrix();
  }

  _applyRtsKeyboardPan(dt) {
    if (this.viewMode !== 'rts') return;
    const speed = Math.max(80, this.mainCamera.position.z * 0.95) * dt;
    this.mainCamera.getWorldDirection(this._tmpFwd);
    this._tmpFwd.z = 0;
    if (this._tmpFwd.lengthSq() > 1e-6) this._tmpFwd.normalize();
    else this._tmpFwd.set(0, 1, 0);
    this._tmpRight.crossVectors(this._tmpFwd, UP).normalize();

    const move = new THREE.Vector3();
    if (this._keys.has('w') || this._keys.has('arrowup')) move.add(this._tmpFwd);
    if (this._keys.has('s') || this._keys.has('arrowdown')) move.sub(this._tmpFwd);
    if (this._keys.has('d') || this._keys.has('arrowright')) move.add(this._tmpRight);
    if (this._keys.has('a') || this._keys.has('arrowleft')) move.sub(this._tmpRight);

    if (move.lengthSq() > 0) {
      move.normalize().multiplyScalar(speed);
      this.mainCamera.position.add(move);
      this.controls.target.add(move);
    }

    if (this._keys.has('q') || this._keys.has('e')) {
      const ang = (this._keys.has('q') ? 1 : -1) * 1.4 * dt;
      const offset = this.mainCamera.position.clone().sub(this.controls.target);
      offset.applyAxisAngle(UP, ang);
      this.mainCamera.position.copy(this.controls.target).add(offset);
    }
  }

  _updateMainCamera(dt) {
    if (this.viewMode === 'rts') {
      this._applyRtsKeyboardPan(dt);
      this.controls.update();
      return;
    }

    const ent = this.entityMap.get(this.targetId);
    if (!ent) {
      this.setViewMode('rts');
      return;
    }

    if (this.viewMode === 'pov') {
      const rect = this.canvas.getBoundingClientRect();
      const aspect = rect.width > 0 && rect.height > 0 ? rect.width / rect.height : 16 / 9;
      this._poseCameraFromEntity(this.mainCamera, ent, aspect);
      return;
    }

    // Chase mode
    const fwd = forwardFromYawPitch(ent.yaw_deg || 0, 0, this._tmpFwd);
    const dist = ent.kind === 'base' ? 65 : ent.kind === 'camera' ? 32 : 20;
    const height = ent.kind === 'base' ? 38 : ent.kind === 'camera' ? 14 : 7.5;
    const desiredPos = new THREE.Vector3(
      ent.pos[0] - fwd.x * dist,
      ent.pos[1] - fwd.y * dist,
      ent.pos[2] + height,
    );
    this.mainCamera.position.lerp(desiredPos, Math.min(1, dt * 6));
    this.mainCamera.fov = 52;
    this.mainCamera.up.copy(UP);
    this._tmpTarget.set(ent.pos[0], ent.pos[1], ent.pos[2] + (ent.kind === 'base' ? 8 : 0));
    this.mainCamera.lookAt(this._tmpTarget);
    this.mainCamera.updateProjectionMatrix();
  }

  // ------------------------------------------------------------------ 2D AR HUD overlay
  _drawSensorHud(hudCanvas, cam, entity) {
    if (!hudCanvas) return;
    const w = hudCanvas.clientWidth;
    const h = hudCanvas.clientHeight;
    if (w <= 0 || h <= 0) return;
    if (hudCanvas.width !== w || hudCanvas.height !== h) {
      hudCanvas.width = w;
      hudCanvas.height = h;
    }
    const ctx = hudCanvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);

    const isIr = entity && entity.meta && entity.meta.sensor_type === 'IR';
    if (isIr) {
      ctx.fillStyle = 'rgba(16, 48, 32, 0.14)';
      ctx.fillRect(0, 0, w, h);
    }

    const hudColor = isIr ? '#4ade80' : '#38bdf8';
    ctx.strokeStyle = hudColor;
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.65;
    const cx = w / 2;
    const cy = h / 2;
    ctx.beginPath();
    ctx.moveTo(cx - 12, cy); ctx.lineTo(cx - 4, cy);
    ctx.moveTo(cx + 4, cy); ctx.lineTo(cx + 12, cy);
    ctx.moveTo(cx, cy - 12); ctx.lineTo(cx, cy - 4);
    ctx.moveTo(cx, cy + 4); ctx.lineTo(cx, cy + 12);
    ctx.stroke();
    ctx.globalAlpha = 1.0;

    // Project threats into 2D viewport
    cam.updateMatrixWorld();
    const camPos = cam.position;
    const camDir = new THREE.Vector3();
    cam.getWorldDirection(camDir);

    for (const ent of this.entityMap.values()) {
      if (ent.kind !== 'threat') continue;
      const worldPos = this._tmpVec.set(ent.pos[0], ent.pos[1], ent.pos[2]);
      const toThreat = worldPos.clone().sub(camPos);
      const dist = toThreat.length();
      if (dist < 2 || toThreat.dot(camDir) <= 0) continue;

      const proj = worldPos.clone().project(cam);
      if (proj.z < -1 || proj.z > 1) continue;
      const sx = (proj.x * 0.5 + 0.5) * w;
      const sy = (-proj.y * 0.5 + 0.5) * h;
      if (sx < -20 || sx > w + 20 || sy < -20 || sy > h + 20) continue;

      const boxSize = Math.max(18, Math.min(64, (2200 / Math.max(25, dist))));
      const bx = sx - boxSize / 2;
      const by = sy - boxSize / 2;

      ctx.strokeStyle = '#ff4d5e';
      ctx.lineWidth = 1.8;
      ctx.strokeRect(bx, by, boxSize, boxSize);

      const conf = ent.meta && ent.meta.confidence ? ` ${Math.round(ent.meta.confidence * 100)}%` : '';
      const label = `${ent.label} ${Math.round(dist)}m${conf}`;
      ctx.font = '600 10px ui-monospace, SFMono-Regular, Menlo, monospace';
      const tw = ctx.measureText(label).width + 8;
      ctx.fillStyle = 'rgba(127, 29, 29, 0.85)';
      ctx.fillRect(bx, Math.max(2, by - 16), tw, 14);
      ctx.fillStyle = '#fecaca';
      ctx.fillText(label, bx + 4, Math.max(12, by - 5));
    }
  }

  // ------------------------------------------------------------------ render loop
  _frame(now) {
    if (this._disposed) return;
    const dt = Math.min(0.1, Math.max(0.001, (now - this._lastTime) / 1000));
    this._lastTime = now;

    // Spin base radar & airborne drone rotors
    const baseEntry = this.entityMeshes.get('base-01');
    if (baseEntry && baseEntry.radar) baseEntry.radar.rotation.z += dt * 1.6;
    for (const [id, entry] of this.entityMeshes.entries()) {
      const ent = this.entityMap.get(id);
      if (ent && ent.kind === 'drone' && ent.status !== 'ready' && entry.rotors) {
        for (const r of entry.rotors) r.rotation.y += dt * 28;
      }
    }

    // Selection ring pulse
    const sel = this.entityMap.get(this.selectedId);
    if (sel) {
      this.selectionRing.visible = true;
      const pulse = 1 + 0.12 * Math.sin(now * 0.006);
      const scale = (sel.kind === 'base' ? 2.6 : 1.0) * pulse;
      this.selectionRing.scale.set(scale, scale, 1);
      this.selectionRing.position.set(sel.pos[0], sel.pos[1], sel.kind === 'camera' ? 0.4 : sel.pos[2]);
    } else {
      this.selectionRing.visible = false;
    }

    // Resize renderer if needed
    const width = this.canvas.clientWidth;
    const height = this.canvas.clientHeight;
    if (width > 0 && height > 0) {
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.floor(width * dpr);
      const targetH = Math.floor(height * dpr);
      if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
        this.renderer.setSize(width, height, false);
        this.mainCamera.aspect = width / height;
        this.mainCamera.updateProjectionMatrix();
      }

      this._updateMainCamera(dt);

      // 1. Render main viewport
      this.renderer.setScissorTest(false);
      this.renderer.setViewport(0, 0, width, height);
      const hideMain = this.viewMode === 'pov' ? this.entityMeshes.get(this.targetId) : null;
      if (hideMain) hideMain.root.visible = false;
      this.renderer.render(this.scene, this.mainCamera);
      if (hideMain) hideMain.root.visible = true;

      if (this.mainHudCanvas) {
        if (this.viewMode === 'pov') {
          this._drawSensorHud(this.mainHudCanvas, this.mainCamera, this.entityMap.get(this.targetId));
        } else {
          const ctx = this.mainHudCanvas.getContext('2d');
          ctx.clearRect(0, 0, this.mainHudCanvas.width, this.mainHudCanvas.height);
        }
      }

      // 2. Render pinned PiP viewports inside the same WebGL context
      if (this.pinnedSlots.length > 0) {
        const canvasRect = this.canvas.getBoundingClientRect();
        this.renderer.setScissorTest(true);
        for (const slot of this.pinnedSlots) {
          const ent = this.entityMap.get(slot.entityId);
          const el = slot.viewportEl;
          if (!ent || !el) continue;
          const r = el.getBoundingClientRect();
          if (r.width <= 4 || r.height <= 4) continue;

          const x = Math.round(r.left - canvasRect.left);
          const y = Math.round(canvasRect.bottom - r.bottom);
          const w = Math.round(r.width);
          const h = Math.round(r.height);
          if (x + w <= 0 || y + h <= 0 || x >= width || y >= height) continue;

          this._poseCameraFromEntity(this.pipCamera, ent, w / h);
          const hidePin = this.entityMeshes.get(ent.id);
          if (hidePin) hidePin.root.visible = false;

          this.renderer.setScissor(x, y, w, h);
          this.renderer.setViewport(x, y, w, h);
          this.renderer.clearDepth();
          this.renderer.render(this.scene, this.pipCamera);

          if (hidePin) hidePin.root.visible = true;
          this._drawSensorHud(slot.hudCanvasEl, this.pipCamera, ent);
        }
        this.renderer.setScissorTest(false);
        this.renderer.setViewport(0, 0, width, height);
      }
    }

    this._rafId = requestAnimationFrame((t) => this._frame(t));
  }

  dispose() {
    this._disposed = true;
    cancelAnimationFrame(this._rafId);
    this.canvas.removeEventListener('pointerdown', this._onPointerDown);
    this.canvas.removeEventListener('pointerup', this._onPointerUp);
    window.removeEventListener('keydown', this._onKeyDown);
    window.removeEventListener('keyup', this._onKeyUp);
    this.controls.dispose();
    this.renderer.dispose();
  }
}
