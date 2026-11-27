import * as THREE from 'three';
import { FBXLoader } from 'three/addons/loaders/FBXLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { clone as skClone } from 'three/addons/utils/SkeletonUtils.js';
import * as CANNON from 'cannon-es';
import { Brain, N_IN, N_OUT, GENES } from './brain.js';

// ---------- settings ----------
const POP = 6, T_MAX = 15, DT = 1 / 300, THINK = 10, SETTLE = 1.0;   // 30 Hz brain, 300 Hz physics
const NETGAIN = 0.5;                                 // how strongly the neural net can override the built-in gait
const MUT_RATE = 0.15, MUT_SIGMA = 0.3;
// balance test: every SHOVE_GAP s the chest gets a forward shove (N*s of impulse), each harder than the last
const SHOVE_N = 6, SHOVE_T0 = 2.5, SHOVE_GAP = 4, SHOVE_DUR = 0.12, SHOVE_J0 = 20, SHOVE_JADD = 12;
const _F = new CANNON.Vec3(), _R = new CANNON.Vec3(0, 0.12, 0);
const MODEL_URL = 'FredTrailer.fbx';
const FLIP_FACING = false;                          // set true if Fred walks backwards
// playroom: Fred's standing brain = the built-in reflexes only (zero net weights). Defaults 1.2 / 0.5 for genes 9 / 11 fall over in ~2 s.
const PLAY_GENES = { 9: 3, 11: 1 };
// recovery stepping: T step time, lift foot clearance, gain / pred scale the landing spot (pred: how much of the capture point's growth
// during the step to plan for; lag: extra time between 'start step' and touchdown), margin shrinks the base of support, cool pause between steps, sep min distance between feet,
// W0 sqrt(g / COM height), maxReach longest step from the hip
const STEP = { T: 0.26, lift: 0.08, gain: 0.8, pred: 0.3, lag: 0, margin: 0.03, cool: 0.1, sep: 0.15, W0: 3.2, maxReach: 0.8, lean: 0.1, kF: 1, kL: 1, on: true };   // lean: standing lean (rad) that puts his weight mid-foot
const G_GROUND = 1, G_FRED = 2, G_PROP = 4;         // collision groups

const V = THREE.Vector3, Q = THREE.Quaternion, M4 = THREE.Matrix4;
const $ = (id) => document.getElementById(id);

// ---------- three.js scene ----------
const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setPixelRatio(devicePixelRatio);
renderer.setSize(innerWidth, innerHeight);
document.body.appendChild(renderer.domElement);
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x15181d);
scene.fog = new THREE.Fog(0x15181d, 25, 70);
const cam = new THREE.PerspectiveCamera(50, innerWidth / innerHeight, 0.1, 300);
cam.position.set(0, 2.2, -6.5);
const ctl = new OrbitControls(cam, renderer.domElement);
ctl.target.set(0, 1, 0);
scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.2));
const sun = new THREE.DirectionalLight(0xffffff, 2);
sun.position.set(4, 8, -3);
scene.add(sun);
scene.add(new THREE.GridHelper(400, 400, 0x444a55, 0x2a2e36));
addEventListener('resize', () => {
  cam.aspect = innerWidth / innerHeight; cam.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
});
const laneX = (i) => (i - (POP - 1) / 2) * 2;
const laneColor = (i) => new THREE.Color().setHSL(i / POP, 0.7, 0.5);
const lanes = [];
for (let i = 0; i < POP; i++) {
  const m = new THREE.Mesh(new THREE.PlaneGeometry(1.7, 400),
    new THREE.MeshBasicMaterial({ color: laneColor(i), transparent: true, opacity: 0.18 }));
  m.rotation.x = -Math.PI / 2; m.position.set(laneX(i), 0.003, 100);
  scene.add(m); lanes.push(m);
}

// ---------- physics ----------
const world = new CANNON.World({ gravity: new CANNON.Vec3(0, -9.81, 0) });
world.solver.iterations = 30;
const mat = new CANNON.Material('m');
world.addContactMaterial(new CANNON.ContactMaterial(mat, mat, { friction: 0.9, restitution: 0 }));
const ground = new CANNON.Body({ mass: 0, shape: new CANNON.Plane(), material: mat, collisionFilterGroup: G_GROUND, collisionFilterMask: G_FRED | G_PROP });
ground.quaternion.setFromEuler(-Math.PI / 2, 0, 0);
world.addBody(ground);
const pmat = new CANNON.Material('p');   // thrown props
world.addContactMaterial(new CANNON.ContactMaterial(pmat, mat, { friction: 0.6, restitution: 0.35 }));
world.addContactMaterial(new CANNON.ContactMaterial(pmat, pmat, { friction: 0.5, restitution: 0.3 }));

// ---------- body layout (matched to the SKEL_* bones of FredTrailer.fbx) ----------
// key, bone, end bone, parent, radius, mass, rest direction (arms hang down)
const SEGS = [
  ['pelvis', 'Pelvis', 'Spine2', null, 0.12, 12],
  ['torso', 'Spine2', 'Neck_1', 'pelvis', 0.14, 18],
  ['head', 'Neck_1', 'Head_end', 'torso', 0.10, 5],
];
for (const s of ['L', 'R']) {
  const o = s === 'L' ? 1 : -1;
  SEGS.push(
    ['uarm' + s, s + '_UpperArm', s + '_Forearm', 'torso', 0.045, 2, [0.12 * o, -1, 0]],
    ['farm' + s, s + '_Forearm', s + '_Hand', 'uarm' + s, 0.04, 1.5, [0.03 * o, -1, 0.12]],
    ['thigh' + s, s + '_Thigh', s + '_Calf', 'pelvis', 0.075, 7],
    ['calf' + s, s + '_Calf', s + '_Foot', 'thigh' + s, 0.06, 4],
    ['foot' + s, s + '_Foot', s + '_Foot_end', 'calf' + s, 0.05, 1.5, null, { half: [0.055, 0.04, 0.12], off: [0, -0.06, 0.07] }],  // real flat foot (the bone points straight down)
  );
}
// muscle joints: child key -> [pitch range (about X), roll range (about Z), max torque N*m, stiffness N*m/rad, damping]
// character faces +Z, left side is +X
const JT = {
  torso: [[-0.3, 0.4], [-0.25, 0.25], 300, 1200, 70],
  head: [[-0.4, 0.5], null, 40, 60, 5],
  uarmL: [[-1.5, 1.0], [-0.1, 1.2], 60, 60, 5], farmL: [[-2.0, 0], null, 40, 40, 4],
  thighL: [[-1.5, 0.7], [-0.3, 0.5], 350, 1200, 70], calfL: [[0, 2.4], null, 300, 1000, 55], footL: [[-0.6, 0.8], null, 220, 1400, 45],
  uarmR: [[-1.5, 1.0], [-1.2, 0.1], 60, 60, 5], farmR: [[-2.0, 0], null, 40, 40, 4],
  thighR: [[-1.5, 0.7], [-0.5, 0.3], 350, 1200, 70], calfR: [[0, 2.4], null, 300, 1000, 55], footR: [[-0.6, 0.8], null, 220, 1400, 45],
};

function segFor(n, segs) {
  const side = n[1] === '_' ? n[0] : '';
  const base = side ? n.slice(2) : n;
  const t = { Spine_Root: 'pelvis', Pelvis: 'pelvis', Spine1: 'pelvis', Spine2: 'torso', Spine3: 'torso', Neck_1: 'torso',
    Head: 'head', Head_end: 'head', Clavicle: 'torso', UpperArm: 'uarm', Forearm: 'farm', Hand: 'farm', Hand_end: 'farm',
    Thigh: 'thigh', Calf: 'calf', Foot: 'foot', Foot_end: 'foot' }[base];
  if (t) return segs[['pelvis', 'torso', 'head'].includes(t) ? t : t + side];
  return null;
}

// ---------- load model ----------
let fbx, ORI, SC, YOFF;
const hud = $('hud');
new FBXLoader().load(MODEL_URL, (obj) => { fbx = obj; try { measure(); init(); } catch (e) { hud.textContent = 'Error: ' + e.message; console.error(e); } },
  undefined, (e) => { hud.textContent = 'Could not load ' + MODEL_URL + ' (serve this folder over http, see README in chat)'; console.error(e); });

// work out upright orientation, facing (+Z), scale and ground offset of the model
function measure() {
  const h = new THREE.Group(); h.add(fbx); scene.add(h); h.updateMatrixWorld(true);
  const B = {}; fbx.traverse((o) => { if (o.isBone) B[o.name] = o; });
  const P = (n) => new V().setFromMatrixPosition(B['SKEL_' + n].matrixWorld);
  const mid = P('L_Foot').add(P('R_Foot')).multiplyScalar(0.5);
  const q1 = new Q().setFromUnitVectors(P('Head').sub(mid).normalize(), new V(0, 1, 0));
  h.quaternion.copy(q1); h.updateMatrixWorld(true);
  const l = P('L_Thigh').sub(P('R_Thigh'));
  const th = Math.atan2(-l.z, l.x) + (FLIP_FACING ? Math.PI : 0);
  ORI = new Q().setFromAxisAngle(new V(0, 1, 0), -th).multiply(q1);
  h.quaternion.copy(ORI); h.updateMatrixWorld(true);
  SC = 1.52 / (P('Head').y - (P('L_Foot').y + P('R_Foot').y) / 2);
  h.scale.setScalar(SC); h.updateMatrixWorld(true);
  YOFF = -Math.min(P('L_Foot_end').y, P('R_Foot_end').y, P('L_Foot').y, P('R_Foot').y) + 0.01;
  scene.remove(h); h.remove(fbx);
}

// ---------- characters ----------
const proxies = [];
function buildChar(i) {
  const holder = new THREE.Group();
  const model = skClone(fbx);
  holder.add(model);
  holder.quaternion.copy(ORI); holder.scale.setScalar(SC); holder.position.set(laneX(i), YOFF, 0);
  scene.add(holder); holder.updateMatrixWorld(true);

  const bl = [], bind = {}; let visible = 0; const px = [];
  model.traverse((o) => {
    if (o.isBone && o.name.startsWith('SKEL_') && !o.name.includes('PhysicsBody')) { bl.push(o); bind[o.name.slice(5)] = o.matrixWorld.clone(); }
    if (o.isMesh) { o.frustumCulled = false; if (!o.name.includes('PhysicsBody')) visible++; }
    if (o.name.includes('PhysicsBody')) px.push(o);
  });
  if (visible > 0) px.forEach((o) => { o.visible = false; proxies.push(o); });  // hide collision-proxy meshes if a real skin exists
  else model.traverse((o) => { if (o.isMesh) o.material = new THREE.MeshStandardMaterial({ color: laneColor(i).offsetHSL(0, 0, 0.1), roughness: 0.6, side: THREE.DoubleSide, flatShading: true }); });

  const pos = (n) => new V().setFromMatrixPosition(bind[n]);
  const quat = (n) => { const q = new Q(); bind[n].decompose(new V(), q, new V()); return q; };
  const segs = {}, cons = [];
  for (const [k, b, e, par, r, mass, rd, box] of SEGS) {
    const p0 = pos(b), p1 = pos(e), d = p1.clone().sub(p0), L = d.length(); d.normalize();
    const qB = quat(b), c = box ? p0.clone().add(new V(...box.off)) : p0.clone().add(p1).multiplyScalar(0.5);
    const hw = box ? box.half : [Math.abs(d.x) * L / 2 + r, Math.abs(d.y) * L / 2 + r, Math.abs(d.z) * L / 2 + r];
    const R = new M4().makeRotationFromQuaternion(qB.clone().invert()).elements;
    const hl = [0, 1, 2].map((a) => Math.max(0.03, Math.abs(R[a]) * hw[0] + Math.abs(R[4 + a]) * hw[1] + Math.abs(R[8 + a]) * hw[2]));
    const qd = rd ? new Q().setFromUnitVectors(d, new V(...rd).normalize()) : new Q();
    const sp = segs[par];
    const rp = sp ? sp.rpiv.clone().add(p0.clone().sub(sp.p0).applyQuaternion(sp.qd)) : p0.clone();
    const rc = rp.clone().add(c.clone().sub(p0).applyQuaternion(qd));
    const rq = qd.clone().multiply(qB);
    const body = new CANNON.Body({ mass, shape: new CANNON.Box(new CANNON.Vec3(...hl)), material: mat,
      linearDamping: 0.02, angularDamping: 0.2, collisionFilterGroup: G_FRED, collisionFilterMask: G_GROUND | G_PROP });
    const I = body.inertia;                                  // beefier inertia = stable stiff muscles
    I.set(Math.max(I.x * 2.5, 0.2), Math.max(I.y * 2.5, 0.2), Math.max(I.z * 2.5, 0.2));
    body.invInertia.set(1 / I.x, 1 / I.y, 1 / I.z); body.updateInertiaWorld(true);
    world.addBody(body);
    const pl = p0.clone().sub(c).applyQuaternion(qB.clone().invert());          // joint pivot in the body's own frame
    segs[k] = { k, body, p0, c, qB, qd, rpiv: rp, rc, restQ: rq, restInv: rq.clone().invert(), par: sp, pl: new CANNON.Vec3(pl.x, pl.y, pl.z) };
    if (sp) {
      const a = p0.clone().sub(sp.c).applyQuaternion(sp.qB.clone().invert());
      const bb = p0.clone().sub(c).applyQuaternion(qB.clone().invert());
      const pc = new CANNON.PointToPointConstraint(sp.body, new CANNON.Vec3(a.x, a.y, a.z), body, new CANNON.Vec3(bb.x, bb.y, bb.z));
      world.addConstraint(pc); cons.push(pc);
    }
  }
  const inertia = (b) => (b.inertia.x + b.inertia.y + b.inertia.z) / 3;
  const joints = []; let oi = 0;
  for (const s of Object.values(segs)) {
    const jt = JT[s.k]; if (!jt) continue;
    const Ip = inertia(s.par.body), Ic = inertia(s.body);
    const Ir = Ip * Ic / (Ip + Ic);
    joints.push({ s, p: s.par, x: jt[0], z: jt[1], maxT: jt[2], kp: Math.min(jt[3], 0.3 * Ir / (DT * DT)), kd: Math.min(jt[4], 0.5 * Ir / DT),
      ox: oi++, oz: jt[1] ? oi++ : -1, ax: 0, az: 0, qD: new Q() });
  }
  const list = [];
  for (const b of bl) {
    const name = b.name.slice(5);
    let s = segFor(name, segs);
    if (!s) { const p = pos(name); s = Object.values(segs).sort((a, b2) => a.c.distanceTo(p) - b2.c.distanceTo(p))[0]; }
    const bodyBind = new M4().compose(s.c, s.qB, new V(1, 1, 1));
    list.push({ bone: b, s, rel: bodyBind.invert().multiply(bind[name]) });
  }
  const ch = { segs, joints, list, holder, cons, brain: null, sm: 0, dead: false, fit: 0, d: 0, dx: 0, upT: 0, deadAt: 0, i,
    restPy: segs.pelvis.rc.y, restHy: segs.head.rc.y, footY: segs.footL.rc.y, x0: laneX(i), z0: 0 };
  for (const s of Object.values(segs)) s.body.ch = ch;
  return ch;
}

function resetChar(ch, brain, dx = 0) {
  for (const s of Object.values(ch.segs)) {
    const b = s.body;
    b.position.set(s.rc.x + dx, s.rc.y + 0.01, s.rc.z);
    b.quaternion.set(s.restQ.x, s.restQ.y, s.restQ.z, s.restQ.w);
    b.velocity.setZero(); b.angularVelocity.setZero(); b.force.setZero(); b.torque.setZero();
  }
  for (const j of ch.joints) { j.ax = 0; j.az = 0; j.qD.identity(); }
  brain.reset(); ch.brain = brain;
  ch.dead = false; ch.fit = ch.d = ch.dx = ch.upT = 0;
  ch.sk = ch.sv = 0; ch.sumJ = ch.maxJ = 0; ch.shoveT = ch.shoveJ = 0; ch.gaitAmp = ch.ph = 0;
  ch.x0 = ch.segs.pelvis.rc.x + dx; ch.z0 = ch.segs.pelvis.rc.z;
  ch.hp = 100; ch.rx = null; ch.str = 1; ch.sw = null; ch.stepCool = 0; ch.ay = undefined; ch.eF = 0; ch.eL = 0;   // playroom state
}

const MV = new M4(), W = new M4(), INV = new M4(), ONE = new V(1, 1, 1), _q = new Q(), _p = new V(), _s = new V();
function poseChar(ch) {          // copy physics bodies onto the FBX bones
  for (const e of ch.list) {
    const b = e.s.body;
    MV.compose(_p.set(b.position.x, b.position.y, b.position.z), _q.set(b.quaternion.x, b.quaternion.y, b.quaternion.z, b.quaternion.w), ONE);
    W.multiplyMatrices(MV, e.rel);
    INV.copy(e.bone.parent.matrixWorld).invert().multiply(W).decompose(e.bone.position, e.bone.quaternion, e.bone.scale);
    e.bone.matrixWorld.copy(W);
  }
}

// ---------- muscles & sensors ----------
const qp = new Q(), qc = new Q(), qT = new Q(), qE = new Q(), qi = new Q(), eul = new THREE.Euler(), _v = new V();
function muscle(j, str) {
  const P = j.p.body, C = j.s.body;
  qp.set(P.quaternion.x, P.quaternion.y, P.quaternion.z, P.quaternion.w);
  qc.set(C.quaternion.x, C.quaternion.y, C.quaternion.z, C.quaternion.w);
  qT.copy(qp).multiply(j.p.restInv).multiply(j.qD).multiply(j.s.restQ);
  qE.copy(qT).multiply(qi.copy(qc).invert());
  if (qE.w < 0) qE.set(-qE.x, -qE.y, -qE.z, -qE.w);
  const s = Math.hypot(qE.x, qE.y, qE.z), k = s > 1e-6 ? 2 * Math.atan2(s, qE.w) / s : 0;
  const pw = P.angularVelocity, cw = C.angularVelocity;
  const kp = j.kp * str;
  let tx = kp * qE.x * k - j.kd * (cw.x - pw.x);
  let ty = kp * qE.y * k - j.kd * (cw.y - pw.y);
  let tz = kp * qE.z * k - j.kd * (cw.z - pw.z);
  const m = Math.hypot(tx, ty, tz), lim = j.maxT * str;
  if (m > lim) { const f = lim / m; tx *= f; ty *= f; tz *= f; }
  C.torque.x += tx; C.torque.y += ty; C.torque.z += tz;
  P.torque.x -= tx; P.torque.y -= ty; P.torque.z -= tz;
}

const inp = new Float32Array(N_IN);
function think(ch, t) {
  const sg = ch.segs, pb = sg.pelvis.body;
  qp.set(pb.quaternion.x, pb.quaternion.y, pb.quaternion.z, pb.quaternion.w).multiply(sg.pelvis.restInv);
  _v.set(0, 1, 0).applyQuaternion(qp); inp[0] = _v.x; inp[1] = _v.y; inp[2] = _v.z;
  _v.set(0, 0, 1).applyQuaternion(qp); inp[3] = _v.x; inp[4] = _v.y; inp[5] = _v.z;
  inp[6] = pb.angularVelocity.x * 0.2; inp[7] = pb.angularVelocity.y * 0.2; inp[8] = pb.angularVelocity.z * 0.2;
  inp[9] = pb.velocity.x * 0.5; inp[10] = pb.velocity.y * 0.5; inp[11] = pb.velocity.z * 0.5;
  ['L', 'R'].forEach((s, n) => {
    const f = sg['foot' + s].body;
    inp[12 + n] = f.position.y < ch.footY + 0.06 ? 1 : 0;
    inp[14 + n] = (f.position.z - pb.position.z) * 2;
  });
  let n = 16;
  for (const j of ch.joints) {              // proprioception: actual joint angles
    const P = j.p.body, C = j.s.body;
    qp.set(P.quaternion.x, P.quaternion.y, P.quaternion.z, P.quaternion.w).multiply(j.p.restInv).invert();
    qc.set(C.quaternion.x, C.quaternion.y, C.quaternion.z, C.quaternion.w).multiply(j.s.restInv);
    eul.setFromQuaternion(qp.multiply(qc), 'XYZ');
    inp[n++] = eul.x / Math.max(Math.abs(j.x[0]), Math.abs(j.x[1]));
    if (j.z) inp[n++] = eul.z / Math.max(Math.abs(j.z[0]), Math.abs(j.z[1]));
  }
  inp[33] = Math.sin(6.2832 * 1.1 * t); inp[34] = Math.cos(6.2832 * 1.1 * t);

  const out = ch.brain.think(inp);
  const G = ch.brain.g, ux = inp[0], uz = inp[2], wx = pb.angularVelocity.x;
  let ramp = Math.min(1, Math.max(0, (t - SETTLE) / 2.0)), ph = 6.2832 * G[0] * Math.max(0, t - SETTLE);
  if (mode === 'balance') {   // stand still; only take steps when the balance error (lean + forward speed) gets too big
    const xi = uz * 0.9 + pb.velocity.z * 0.4;
    const need = t < SETTLE ? 0 : Math.min(1, Math.max(0, (xi - G[14]) / G[15]));
    ch.gaitAmp += (need - ch.gaitAmp) * (need > ch.gaitAmp ? 0.5 : 0.04);
    ch.ph += 6.2832 * G[0] * ch.gaitAmp * THINK * DT;
    ramp = ch.gaitAmp; ph = ch.ph;
  }
  if (mode === 'play') {      // stand; reactions and recovery steps instead of the walking gait
    ramp = 0; ph = 0; rxTick(ch, pb, Math.hypot(ux, uz));
    if (STEP.on && (!ch.rx || ch.rx.step) && !ch.gu) stepPlan(ch, t); else ch.sw = null;
  }
  const uzr = ch.gu ? 0 : mode === 'play' ? uz - STEP.lean + STEP.kF * ch.eF : uz;     // lean / roll error the reflexes act on; in the playroom it also counts where the capture point is relative to his feet
  const uxr = ch.gu ? 0 : mode === 'play' ? ux + STEP.kL * ch.eL : ux;
  const ang = (o, r) => (o >= 0 ? o * r[1] : -o * r[0]);
  const netg = t >= SETTLE ? NETGAIN : 0;
  const lim = (v, r) => Math.min(r[1], Math.max(r[0], v));
  for (const j of ch.joints) {
    const k = j.s.k, isL = k.endsWith('L'), nm = k.replace(/[LR]$/, ''), f = ph + (isL ? 0 : Math.PI);
    let bx = 0, bz = 0;                     // built-in gait + balance reflexes
    if (nm === 'thigh') { bx = -ramp * G[1] * Math.sin(f) + G[11] * uzr; bz = (isL ? 1 : -1) * ramp * G[6] * Math.sin(f + G[7]) - 0.5 * G[11] * uxr; }
    else if (nm === 'calf') bx = G[13] + ramp * G[2] * Math.max(0, Math.cos(f + G[3]));
    else if (nm === 'foot') bx = ramp * G[4] * Math.sin(f + G[5]) + G[9] * uzr + G[10] * wx;
    else if (k === 'torso') { bx = G[8] - 0.3 * uzr; bz = 0.3 * uxr; }
    else if (nm === 'uarm') bx = ramp * G[12] * Math.sin(f);
    else if (nm === 'farm') bx = -0.25;
    if (ch.sw && isL === ch.sw.isL) {       // swing leg of a recovery step
      const ik = ch.sw.ik;
      if (nm === 'thigh') { bx = ik.hx; bz = ik.hz; } else if (nm === 'calf') bx = ik.k; else if (nm === 'foot') bx = ik.f;
    }
    if (ch.rx) [bx, bz] = rxJoint(ch, k, nm, isL, bx, bz, G, uz);
    const tx = lim(bx + netg * ang(out[j.ox], j.x), j.x);                 // neural net adds corrections
    const tz = j.z ? lim(bz + netg * ang(out[j.oz], j.z), j.z) : 0;
    const sm = ch.sw && isL === ch.sw.isL && (nm === 'thigh' || nm === 'calf' || nm === 'foot') ? 0.9 : 0.5;     // the swing leg follows its target almost directly
    j.ax += (tx - j.ax) * sm;
    if (j.z) j.az += (tz - j.az) * sm;
    j.qD.setFromEuler(eul.set(j.ax, 0, j.az, 'XYZ'));
  }
}

function judge(ch, t) {
  const pb = ch.segs.pelvis.body, hb = ch.segs.head.body;
  if (ch.dead || ch.gu) return;
  ch.d = pb.position.z - ch.z0; ch.dx = Math.abs(pb.position.x - ch.x0); ch.upT = t;
  qp.set(pb.quaternion.x, pb.quaternion.y, pb.quaternion.z, pb.quaternion.w).multiply(ch.segs.pelvis.restInv);
  const upY = _v.set(0, 1, 0).applyQuaternion(qp).y;
  if (pb.position.y < ch.restPy * 0.62 || hb.position.y < ch.restHy * 0.55 || upY < 0.3) { ch.dead = true; ch.deadAt = t; }
  ch.fit = mode === 'walk' ? ch.d - 0.5 * ch.dx + 0.15 * ch.upT
    : ch.sumJ / 10 + 0.1 * ch.upT - 0.3 * ch.dx - 0.15 * Math.abs(ch.d);   // balance: survive harder shoves, stay put
}

// ---------- evolution ----------
let paused = false, chars = [], gen = 0, t = 0, stepN = 0, speed = 1, bestEver = -99, lastRes = [], log = [], mode = 'walk', shoveScale = 1;
function init() {
  for (let i = 0; i < POP; i++) chars.push(buildChar(i));
  newPop();
  $('speed').onclick = (e) => { if (e.target.dataset.s) speed = +e.target.dataset.s; };
  $('restart').onclick = newPop;
  $('modes').onclick = (e) => { if (e.target.dataset.m) setMode(e.target.dataset.m); };
  $('shove').onclick = () => chars.forEach((c) => shove(c, +$('shoveJ').value));
  $('shoveJ').oninput = (e) => ($('shoveL').textContent = e.target.value);
  markMode();
  buildPlayUI(); setupPlay();
  $('save').onclick = saveFile;
  $('load').onclick = () => $('file').click();
  $('file').onchange = loadFile;
  $('resume').onclick = () => { try { restore(JSON.parse(localStorage.getItem(LS_KEY))); flash('resumed autosave'); } catch (e) { flash('no autosave found'); } };
  $('fold').onclick = () => { const f = $('body').classList.toggle('hidden'); $('fold').textContent = f ? '+' : '–'; };
  setupFreecam();
  addEventListener('keydown', (e) => {
    if (e.code === 'KeyP') proxies.forEach((o) => (o.visible = !o.visible));
    if (e.code === 'Space') { paused = !paused; e.preventDefault(); }
    if (e.code === 'KeyH') $('panel').classList.toggle('hidden');
    if (e.code === 'KeyC') setFree(!free);
    if (e.code === 'KeyB') setMode(mode === 'walk' ? 'balance' : 'walk');
    if (e.code === 'KeyG') live.forEach((c) => shove(c, +$('shoveJ').value));
    if (mode === 'play') {
      if (e.code === 'Digit1') throwProp('ball'); if (e.code === 'Digit2') throwProp('box'); if (e.code === 'Digit3') throwProp('crate');
      if (e.code === 'BracketLeft') nudgeSpeed(-1); if (e.code === 'BracketRight') nudgeSpeed(1);
      if (e.code === 'KeyR') resetPlay(); if (e.code === 'KeyU') { const c = live[0]; if (c.dead) reviveAndGetUp(c); } if (e.code === 'KeyX') setReact(live[0], null);
      if (e.code === 'KeyM') { muted = !muted; flash(muted ? 'muted' : 'sound on'); }
    }
  });
  if (localStorage.getItem(LS_KEY)) $('resume').style.display = '';
  setMode('play');
  requestAnimationFrame(frame);
}

// ---------- save / load ----------
const LS_KEY = 'euphoriaWalkerAutosave';
function flash(msg) { const f = $('flash'); f.textContent = msg; f.style.opacity = 1; clearTimeout(flash.t); flash.t = setTimeout(() => (f.style.opacity = 0), 2500); }
function snapshot() { return { v: 1, gen, bestEver, scale: shoveScale, brains: (mode === 'play' && popBrains ? popBrains : chars.map((c) => c.brain)).map((b) => ({ w: Array.from(b.w), g: Array.from(b.g) })) }; }
function restore(d) {
  if (!d || !Array.isArray(d.brains) || !d.brains.length) throw new Error('not a save file');
  const ref = chars[0].brain;
  const pad = (g) => Float32Array.from(GENES, (x, i) => (i < g.length ? g[i] : x[1]));   // old saves lack the newer genes
  for (const b of d.brains) if (b.w.length !== ref.w.length || b.g.length > ref.g.length) throw new Error('save is from a different brain layout');
  gen = d.gen | 0; shoveScale = d.scale ?? 1; bestEver = d.bestEver ?? -99; log = []; lastRes = []; t = 0; stepN = 0;
  chars.forEach((c, i) => { const b = d.brains[i]; resetChar(c, i < d.brains.length ? new Brain(b.w, pad(b.g)) : new Brain(d.brains[0].w, pad(d.brains[0].g)).mutate(MUT_RATE, MUT_SIGMA)); });
}
function saveFile() {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(snapshot())], { type: 'application/json' }));
  a.download = `euphoria-walker-gen${gen}.json`; a.click(); URL.revokeObjectURL(a.href);
  flash('saved gen ' + gen);
}
function loadFile(e) {
  const f = e.target.files[0]; if (!f) return;
  const r = new FileReader();
  r.onload = () => { try { restore(JSON.parse(r.result)); flash('loaded gen ' + gen); } catch (err) { flash('load failed: ' + err.message); } };
  r.readAsText(f); e.target.value = '';
}

// ---------- free camera ----------
let free = false, yaw = 0, pitch = 0, fspeed = 4, looking = false;
const keys = new Set(), _d = new V();
function setFree(on) {
  free = on; ctl.enabled = !on;
  cam.getWorldDirection(_d);
  if (on) { yaw = Math.atan2(-_d.x, -_d.z); pitch = Math.asin(_d.y); cam.rotation.order = 'YXZ'; }
  else { ctl.target.copy(cam.position).addScaledVector(_d, 6); cam.rotation.order = 'XYZ'; }
  $('hint').textContent = on ? 'FREECAM  WASD move · Q/E down/up · Shift fast · wheel speed · drag look · C follow cam' : hintText();
}
function setupFreecam() {
  const el = renderer.domElement;
  el.addEventListener('contextmenu', (e) => e.preventDefault());
  el.addEventListener('pointerdown', (e) => { if (free) { looking = true; el.setPointerCapture(e.pointerId); } });
  el.addEventListener('pointerup', () => (looking = false));
  el.addEventListener('pointermove', (e) => { if (free && looking) { yaw -= e.movementX * 0.003; pitch = Math.max(-1.5, Math.min(1.5, pitch - e.movementY * 0.003)); } });
  el.addEventListener('wheel', (e) => { if (free) fspeed = Math.max(0.5, Math.min(80, fspeed * (e.deltaY < 0 ? 1.15 : 0.87))); });
  addEventListener('keydown', (e) => keys.add(e.code));
  addEventListener('keyup', (e) => keys.delete(e.code));
  addEventListener('blur', () => keys.clear());
  $('hint').textContent = hintText();
}
function moveFree(dt) {
  cam.rotation.set(pitch, yaw, 0, 'YXZ');
  cam.getWorldDirection(_d);
  const sp = fspeed * dt * (keys.has('ShiftLeft') || keys.has('ShiftRight') ? 3 : 1);
  const f = (keys.has('KeyW') ? 1 : 0) - (keys.has('KeyS') ? 1 : 0);
  const r = (keys.has('KeyD') ? 1 : 0) - (keys.has('KeyA') ? 1 : 0);
  const u = (keys.has('KeyE') ? 1 : 0) - (keys.has('KeyQ') ? 1 : 0);
  cam.position.addScaledVector(_d, f * sp);
  cam.position.x += Math.cos(yaw) * r * sp; cam.position.z -= Math.sin(yaw) * r * sp;
  cam.position.y = Math.max(0.1, cam.position.y + u * sp);
}
function newPop() {
  gen = 0; t = 0; stepN = 0; bestEver = -99; lastRes = []; log = []; shoveScale = 1;
  chars.forEach((c) => resetChar(c, new Brain()));
}
function evolve() {
  const r = [...chars].sort((a, b) => b.fit - a.fit);
  lastRes = r.map((c) => c.fit); bestEver = Math.max(bestEver, r[0].fit);
  log.unshift(mode === 'walk' ? `gen ${gen}: best ${r[0].d.toFixed(2)} m (fit ${r[0].fit.toFixed(2)})`
    : `gen ${gen}: best ${r[0].sv}/${SHOVE_N} shoves, up to ${r[0].maxJ.toFixed(0)} Ns`);
  if (mode === 'balance' && r[0].sv >= SHOVE_N) { shoveScale *= 1.15; log.unshift(`shoves now x${shoveScale.toFixed(2)}`); }   // someone survived them all -> harder
  log.length = Math.min(log.length, 8);
  const el = r.slice(0, 3).map((c) => c.brain);             // 3 furthest walkers survive
  const kids = el.map((b, i) => Brain.cross(b, el[(i + 1 + Math.floor(Math.random() * 2)) % 3]).mutate(MUT_RATE, MUT_SIGMA)); // 3 mutated from them
  [...el, ...kids].forEach((b, i) => resetChar(chars[i], b));
  gen++; t = 0; stepN = 0;
  try { localStorage.setItem(LS_KEY, JSON.stringify(snapshot())); $('resume').style.display = ''; } catch (e) {}
}

// ---------- balance test ----------
const tEnd = () => (mode === 'walk' ? T_MAX : SHOVE_T0 + SHOVE_N * SHOVE_GAP + 0.15);
const shoveJ = (k) => (SHOVE_J0 + k * SHOVE_JADD) * shoveScale;
function shove(ch, J) { if (!ch.dead) { ch.shoveJ = J; ch.shoveT = SHOVE_DUR; } }
function balanceTick(ch) {   // every SHOVE_GAP s: credit the last shove if still standing, then deliver the next, harder one
  if (ch.dead || ch.sk > SHOVE_N || t < SHOVE_T0 + ch.sk * SHOVE_GAP) return;
  if (ch.sk > 0) { ch.sv++; ch.maxJ = shoveJ(ch.sk - 1); ch.sumJ += ch.maxJ; }
  if (ch.sk < SHOVE_N) shove(ch, shoveJ(ch.sk));
  ch.sk++;
}
function markMode() { [...$('modes').children].forEach((b) => (b.style.borderColor = b.dataset.m === mode ? '#8cf' : '')); }
let live = [], popBrains = null, playBrain = null;   // live = the characters being simulated (all of them, or just Fred in the playroom)
const setIn = (ch, on) => {                // add / remove a character's bodies and joints from the physics world
  for (const b of Object.values(ch.segs).map((s) => s.body)) { if (on) world.addBody(b); else world.removeBody(b); }
  for (const c of ch.cons) { if (on) { if (!world.constraints.includes(c)) world.addConstraint(c); } else world.removeConstraint(c); }
};
function setMode(m) {
  const prev = mode;
  if (prev === 'play' && m !== 'play') chars.forEach((c, i) => (c.brain = popBrains[i]));     // give the evolving population its brains back
  if (m === 'play' && prev !== 'play') { popBrains = chars.map((c) => c.brain); playBrain = playBrain || makePlayBrain(); }
  mode = m; t = 0; stepN = 0; bestEver = -99; log = []; markMode();
  live = m === 'play' ? [chars[0]] : chars;
  chars.forEach((c) => { c.holder.visible = live.includes(c); setIn(c, live.includes(c)); });
  lanes.forEach((l) => (l.visible = m !== 'play'));
  $('playui').style.display = m === 'play' ? '' : 'none';
  ctl.mouseButtons = m === 'play' ? { LEFT: -1, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.ROTATE } : { LEFT: THREE.MOUSE.ROTATE, MIDDLE: THREE.MOUSE.DOLLY, RIGHT: THREE.MOUSE.PAN };
  if (m === 'play') { cam.position.set(2.6, 1.6, 3.8); ctl.target.set(0, 0.95, 0); } else if (prev === 'play') { cam.position.set(0, 2.2, -6.5); ctl.target.set(0, 1, 0); }
  chars.forEach((c, i) => (m === 'play' && i === 0 ? resetChar(c, playBrain, -laneX(0)) : resetChar(c, c.brain)));   // same brains, fresh round
  clearProps();
  if (!free) $('hint').textContent = hintText();
  flash(m === 'play' ? 'playroom' : m === 'balance' ? 'balance test: stand, get shoved, recover' : 'walk test');
}

function step() {
  if (stepN % THINK === 0) {
    for (const ch of live) {
      judge(ch, t);
      if (mode === 'balance') balanceTick(ch);
      if (thinks(ch)) think(ch, t);
    }
  }
  for (const ch of live) {
    const str = ch.dead && !(ch.rx && ch.rx.name === 'writhe') ? 0.08 : ch.str;
    for (const j of ch.joints) muscle(j, str);
    if (ch.shoveT > 0) { _F.set(0, 0, ch.shoveJ / SHOVE_DUR); ch.segs.torso.body.applyForce(_F, _R); ch.shoveT -= DT; }   // push on the chest
  }
  if (drag) applyDrag();
  if (mode === 'play') live.forEach(getupTick);
  world.step(DT); t += DT; stepN++;
  if (mode !== 'play' && (t >= tEnd() || chars.every((c) => c.dead && t - c.deadAt > 1))) evolve();
}

// ---------- hud ----------
const cv = $('neurons').getContext('2d');
function drawHud(leader) {
  const play = mode === 'play';
  $('title').textContent = play ? 'Playroom' : `Gen ${gen}`;
  $('sub').textContent = play ? `${fmtSpeed()} · hp ${Math.max(0, live[0].hp) | 0}` : `${mode === 'balance' ? 'bal x' + shoveScale.toFixed(2) + ' ' : ''}${t.toFixed(0)}/${tEnd().toFixed(0)}s · best ${bestEver > -99 ? bestEver.toFixed(1) : '-'}`;
  hud.innerHTML = play ? playHud() : chars.map((c, i) => {
    const tag = gen === 0 ? '' : i < 3 ? '★' : '✦';
    return `<div style="color:#${laneColor(i).getHexString()}">● ${i + 1}${tag} ${mode === 'walk' ? c.d.toFixed(1) + 'm' : c.sv + '/' + SHOVE_N + ' ' + c.maxJ.toFixed(0) + 'Ns'}${c.dead ? ' ✗' : ''}</div>`;
  }).join('');
  $('log').innerHTML = log.join('<br>');
  cv.clearRect(0, 0, 200, 50);
  const b = leader.brain;
  const bar = (v, x, c) => { cv.fillStyle = c; cv.fillRect(x, v < 0 ? 25 : 25 - v * 22, 4, Math.abs(v) * 22 || 1); };
  Array.from(b.h).forEach((v, i) => bar(v, 2 + i * 7, '#8cf'));
  Array.from(b.out).forEach((v, i) => bar(v, 96 + i * 6, '#fc8'));
}

// ================= PLAYROOM =================
// ---------- reactions: muscle overlays on top of the balance controller ----------
// name: [duration s (0 = until cancelled), muscle strength, keeps recovery-stepping, what follows]
const RX = { drunk: [14, 1, true], wave: [4, 1, true], flinch: [0.9, 1, true], clutch: [2.4, 1, true], brace: [0, 1, true],
  taser: [2.5, 0.8, false, 'limp'], writhe: [8, 0.45, false, 'limp'], limp: [0, 0.08, false] };
function setReact(ch, name, part) {
  const d = RX[name];
  if (!d) { ch.rx = null; ch.str = 1; return; }
  ch.rx = { name, t0: t, dur: d[0], step: d[2], then: d[3], part, seed: Math.random() * 100, next: t + 0.4 };
  ch.str = d[1];
}
const thinks = (ch) => (ch.rx ? ch.rx.name === 'writhe' || (!ch.dead && ch.rx.name !== 'limp') : !ch.dead);
const hitReact = (ch, part) => { if (ch.dead || (ch.rx && ch.rx.name !== 'brace')) return; if (part) setReact(ch, 'clutch', part); else if (!ch.rx) setReact(ch, 'flinch'); };
function damage(ch, amt, part) {     // GTA V: a headshot drops you instantly; any other fatal hit leaves you writhing and clutching the wound before you go still
  ch.hp -= amt;
  if (ch.hp <= 0 && !ch.dead) { ch.dead = true; ch.deadAt = t; ch.sw = null; setReact(ch, part === 'head' ? 'limp' : 'writhe'); }
}
function rxTick(ch, pb, tilt) {          // expiry, auto-brace when falling, drunk shoves
  const r = ch.rx;
  if (!r) { if (tilt > 0.5 && !ch.gu) setReact(ch, 'brace'); return; }
  if (r.dur && t - r.t0 > r.dur) setReact(ch, r.then);
  else if (r.name === 'brace' && tilt < 0.25) setReact(ch, null);
  else if (r.name === 'drunk' && t > r.next) {
    r.next = t + 0.5 + Math.random();
    pb.applyImpulse(new CANNON.Vec3((Math.random() - 0.5) * 16, 0, (Math.random() - 0.35) * 16), new CANNON.Vec3(0, 0.15, 0));
  }
}
function rxJoint(ch, k, nm, isL, bx, bz, G, uz) {   // returns the reaction's target for one joint
  const r = ch.rx, tt = t - r.t0, s = isL ? 1 : -1, w = 6.2832, sd = r.seed, R = JT[k];
  const sn = (f, p) => Math.sin(w * f * tt + sd * (p + 1));
  switch (r.name) {
    case 'wave':
      if (nm === 'uarm' && !isL) { bx = -1.3; bz = -0.25; } else if (nm === 'farm' && !isL) bx = -1.25 + 0.5 * sn(2.8, 0);
      break;
    case 'drunk':
      if (k === 'torso') { bx += 0.22 * sn(0.33, 0); bz += 0.25 * sn(0.27, 1); }
      else if (nm === 'head') bx += 0.25 * sn(0.5, 2);
      else if (nm === 'thigh') bz += s * 0.1 * sn(0.4, 3);
      else if (nm === 'foot') bx -= 0.5 * G[9] * uz;              // sloppy ankle reflex
      else if (nm === 'uarm') { bx += 0.5 * sn(0.6, 4 + s); bz += s * (0.3 + 0.3 * sn(0.45, 5)); }
      break;
    case 'flinch':
      if (nm === 'uarm') { bx = -1.25; bz = s * 0.3; } else if (nm === 'farm') bx = -1.9;
      else if (k === 'torso') bx += 0.3; else if (nm === 'head') bx += 0.35;
      else if (nm === 'thigh') bx -= 0.25; else if (nm === 'calf') bx += 0.5; else if (nm === 'foot') bx -= 0.25;
      break;
    case 'clutch': {                                         // hands go to the wound, body folds around it
      const pt = r.part || 'torso', side = pt.endsWith('L') ? 1 : pt.endsWith('R') ? -1 : 0, ph = tt < 0.25 ? tt / 0.25 : 1;
      if (pt === 'head') { if (nm === 'uarm') { bx = -1.6 * ph; bz = s * 0.35; } else if (nm === 'farm') bx = -2.1 * ph; else if (nm === 'head') bx += 0.35 * ph; else if (k === 'torso') bx += 0.25 * ph; }
      else if (pt.startsWith('uarm') || pt.startsWith('farm') || pt.startsWith('hand')) {
        if (nm === 'uarm') { if (s === side) { bx = -0.3; bz = s * 0.15; } else { bx = -0.9 * ph; bz = -s * 0.7 * ph; } } else if (nm === 'farm' && s !== side) bx = -1.6 * ph; else if (k === 'torso') bx += 0.3 * ph;
      } else if (pt.startsWith('thigh') || pt.startsWith('calf') || pt.startsWith('foot')) {
        if (nm === 'uarm') { bx = -0.6 * ph; bz = s * 0.1; } else if (nm === 'farm') bx = -0.8 * ph; else if (k === 'torso') bx += 0.55 * ph;
        else if (s === side) { if (nm === 'thigh') bx -= 0.35 * ph; else if (nm === 'calf') bx += 0.9 * ph; }   // the hit leg is pulled up
      } else {
        if (nm === 'uarm') { bx = -0.75 * ph; bz = -s * 0.25 * ph; } else if (nm === 'farm') bx = -1.7 * ph; else if (k === 'torso') bx += 0.55 * ph; else if (nm === 'head') bx += 0.3 * ph;
      }
      break; }
    case 'brace': {
      const fwd = uz >= 0;
      if (nm === 'uarm') { bx = fwd ? -1.3 : 0.8; bz = s * 0.5; } else if (nm === 'farm') bx = fwd ? -0.3 : 0;
      else if (nm === 'head') bx = fwd ? -0.3 : 0.4;
      break; }
    case 'taser': case 'writhe': if (R) {                         // taser: random every tick; writhe: slow wandering over the whole range
      const rnd = r.name === 'taser';
      const u = rnd ? Math.random() : 0.5 + 0.5 * Math.sin(w * (0.25 + (k.length % 5) * 0.11) * tt + sd + k.charCodeAt(0));
      const u2 = rnd ? Math.random() : 0.5 + 0.5 * Math.sin(w * (0.3 + (k.length % 4) * 0.13) * tt + sd * 2 + k.charCodeAt(1));
      bx = R[0][0] + (R[0][1] - R[0][0]) * u; if (R[1]) bz = R[1][0] + (R[1][1] - R[1][0]) * u2;
    } break;
  }
  return [bx, bz];
}

// ---------- recovery stepping (capture point) ----------
// Where the body is heading: xi = COM + COM velocity / W0. If xi leaves the base of support (both feet) he takes a step that
// puts the swing foot on xi; the swing leg is driven by 2-link IK to a foot path computed in world space every think tick.
const onGround = (b) => world.contacts.some((c) => (c.bi === b || c.bj === b) && (c.bi.collisionFilterGroup === G_GROUND || c.bj.collisionFilterGroup === G_GROUND));
const ankle = (ch, L) => { const s = ch.segs['foot' + L]; return s.body.pointToWorldFrame(s.pl); };
function legIK(ch, sw, ax, ay, az) {
  const sg = ch.segs, L = sw.isL ? 'L' : 'R', th = sg['thigh' + L], hip = th.body.pointToWorldFrame(th.pl);
  if (!ch.l1) { ch.l1 = sg.calfL.rpiv.distanceTo(sg.thighL.rpiv); ch.l2 = sg.footL.rpiv.distanceTo(sg.calfL.rpiv); }
  const l1 = ch.l1, l2 = ch.l2, pb = sg.pelvis.body;
  qp.set(pb.quaternion.x, pb.quaternion.y, pb.quaternion.z, pb.quaternion.w).multiply(sg.pelvis.restInv).invert();
  _v.set(ax - hip.x, ay - hip.y, az - hip.z).applyQuaternion(qp);                    // into the pelvis' rest frame (x left, y up, z forward)
  const cl = (x, a, b) => Math.min(b, Math.max(a, x));
  const r = cl(_v.length(), Math.abs(l1 - l2) + 0.03, l1 + l2 - 0.01); _v.normalize();
  const kf = Math.PI - Math.acos(cl((l1 * l1 + l2 * l2 - r * r) / (2 * l1 * l2), -1, 1));              // knee flexion
  const al = Math.acos(cl((l1 * l1 + r * r - l2 * l2) / (2 * l1 * r), -1, 1)), c = Math.cos(al), s = Math.sin(al);
  let ux = _v.x, uy = _v.y * c + _v.z * s, uz = -_v.y * s + _v.z * c;                       // thigh points ahead of the hip->foot line (knee bends backwards)
  const n = Math.hypot(ux, uy, uz); ux /= n; uy /= n; uz /= n;
  sw.ik.hx = Math.atan2(-uz, -uy); sw.ik.hz = Math.asin(cl(ux, -1, 1)); sw.ik.k = kf; sw.ik.f = -(sw.ik.hx + kf);   // hip pitch, hip roll, knee, flat foot
}
function stepTarget(ch, isL, st, F, tRem) {   // ankle position for the swing foot: foot centre on where the capture point will be at touchdown
  const sa = ankle(ch, isL ? 'R' : 'L'), sh = ch.segs[isL ? 'thighL' : 'thighR'], hip = sh.body.pointToWorldFrame(sh.pl);
  const px = sa.x + F.x * 0.07, pz = sa.z + F.z * 0.07;                           // pressure point: middle of the stance foot
  const grow = Math.exp(STEP.W0 * STEP.pred * (tRem + STEP.lag)) * STEP.gain;                   // xi - p grows exponentially while he is falling
  let tx = px + (st.cx + st.vx / STEP.W0 - px) * grow - F.x * 0.07, tz = pz + (st.cz + st.vz / STEP.W0 - pz) * grow - F.z * 0.07;
  let dx = tx - sa.x, dz = tz - sa.z, d = Math.hypot(dx, dz);
  if (d < STEP.sep) { if (d < 1e-3) { dx = F.z * (isL ? 1 : -1); dz = -F.x * (isL ? 1 : -1); d = Math.hypot(dx, dz); } tx = sa.x + dx / d * STEP.sep; tz = sa.z + dz / d * STEP.sep; }
  const hx = tx - hip.x, hz = tz - hip.z, hd = Math.hypot(hx, hz);
  if (hd > STEP.maxReach) { tx = hip.x + hx / hd * STEP.maxReach; tz = hip.z + hz / hd * STEP.maxReach; }
  return [tx, tz];
}
function stepPlan(ch, tt) {
  const sg = ch.segs, pb = sg.pelvis.body;
  qp.set(pb.quaternion.x, pb.quaternion.y, pb.quaternion.z, pb.quaternion.w).multiply(sg.pelvis.restInv);
  _v.set(0, 0, 1).applyQuaternion(qp);
  const hl = Math.hypot(_v.x, _v.z) || 1, F = { x: _v.x / hl, z: _v.z / hl }, Lx = F.z, Lz = -F.x;   // yaw frame: forward / left
  const st = { cx: 0, cz: 0, vx: 0, vz: 0 }; let M = 0;
  for (const s of Object.values(sg)) { const b = s.body, m = b.mass; M += m; st.cx += m * b.position.x; st.cz += m * b.position.z; st.vx += m * b.velocity.x; st.vz += m * b.velocity.z; }
  st.cx /= M; st.cz /= M; st.vx /= M; st.vz /= M;
  const aL = ankle(ch, 'L'), aR = ankle(ch, 'R');
  ch.ay = Math.min(ch.ay ?? 9, aL.y, aR.y);                                     // ankle height when a foot is on the floor
  const fL = aL.x * F.x + aL.z * F.z, lL = aL.x * Lx + aL.z * Lz, fR = aR.x * F.x + aR.z * F.z, lR = aR.x * Lx + aR.z * Lz;
  const xf = (st.cx + st.vx / STEP.W0) * F.x + (st.cz + st.vz / STEP.W0) * F.z, xl = (st.cx + st.vx / STEP.W0) * Lx + (st.cz + st.vz / STEP.W0) * Lz;
  // where the capture point is relative to the middle of the feet that are carrying him (one foot while the other swings)
  const sf = ch.sw ? (ch.sw.isL ? fR : fL) : (fL + fR) / 2, sl = ch.sw ? (ch.sw.isL ? lR : lL) : (lL + lR) / 2;
  ch.eF = xf - (sf + 0.07); ch.eL = xl - sl;
  if (!ch.sw) {
    if (tt < ch.stepCool) return;
    if (!onGround(sg.footL.body) || !onGround(sg.footR.body)) return;          // both feet down before a new step
    const m = STEP.margin;
    const f0 = Math.min(fL, fR) - 0.05 + m, f1 = Math.max(fL, fR) + 0.19 - m, l0 = Math.min(lL, lR) - 0.055 + m, l1 = Math.max(lL, lR) + 0.055 - m;
    const ef = xf < f0 ? xf - f0 : xf > f1 ? xf - f1 : 0, el = xl < l0 ? xl - l0 : xl > l1 ? xl - l1 : 0;
    if (Math.hypot(ef, el) < 0.005) return;                                     // capture point inside the feet: just stand
    const [tLx, tLz] = stepTarget(ch, true, st, F, STEP.T), [tRx, tRz] = stepTarget(ch, false, st, F, STEP.T);
    const dL = Math.hypot(aL.x - tLx, aL.z - tLz), dR = Math.hypot(aR.x - tRx, aR.z - tRz);
    const isL = Math.abs(dL - dR) < 0.04 ? !ch.lastL : dL > dR;                 // the trailing foot steps (alternate when equal)
    const a = isL ? aL : aR, tg = isL ? [tLx, tLz] : [tRx, tRz];
    ch.sw = { isL, t0: tt, px: a.x, pz: a.z, tx: tg[0], tz: tg[1], ik: { hx: 0, hz: 0, k: 0, f: 0 } };
  }
  const w = ch.sw, s = (tt - w.t0) / STEP.T;
  if (s >= 1) { ch.lastL = w.isL; ch.sw = null; ch.stepCool = tt + STEP.cool; return; }
  if (s < 0.5) { const [nx, nz] = stepTarget(ch, w.isL, st, F, STEP.T * (1 - s)); w.tx += (nx - w.tx) * 0.5; w.tz += (nz - w.tz) * 0.5; }   // keep aiming while the foot is in the air
  const e = s * (2 - s);                                                     // fast start, soft landing
  legIK(ch, w, w.px + (w.tx - w.px) * e, ch.ay + STEP.lift * Math.sin(Math.PI * s), w.pz + (w.tz - w.pz) * e);
}

// ---------- sound (tiny synth, no assets) ----------
let actx = null, muted = false; const sfxT = {};
function sfx(kind, v = 1) {
  if (muted) return;
  const now = performance.now(); if (now - (sfxT[kind] || 0) < 60) return; sfxT[kind] = now;
  try {
    actx = actx || new AudioContext(); if (actx.state === 'suspended') actx.resume();
    const T = actx.currentTime, g = actx.createGain(); g.connect(actx.destination);
    if (kind === 'gun') {
      const n = actx.sampleRate * 0.18, buf = actx.createBuffer(1, n, actx.sampleRate), a = buf.getChannelData(0);
      for (let i = 0; i < n; i++) a[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / n, 3);
      const s = actx.createBufferSource(); s.buffer = buf; s.connect(g); g.gain.value = 0.35; s.start(T);
    } else {
      const o = actx.createOscillator(); o.frequency.setValueAtTime(130, T); o.frequency.exponentialRampToValueAtTime(40, T + 0.12);
      g.gain.setValueAtTime(Math.min(0.5, 0.05 * v), T); g.gain.exponentialRampToValueAtTime(0.001, T + 0.14); o.connect(g); o.start(T); o.stop(T + 0.15);
    }
  } catch (e) {}
}

// ---------- props, picking, poke / drag / shoot ----------
const props = [], fxs = [];
const PROPS = { ball: { r: 0.17, m: 3, v: 16, col: 0xe0883a }, box: { s: 0.35, m: 8, v: 12, col: 0x7aa6c2 }, crate: { s: 0.55, m: 22, v: 9, col: 0xb08a5a } };
const ray = new THREE.Raycaster(), _ndc = new THREE.Vector2();
ray.setFromCamera(_ndc.set(0, 0), cam);
let drag = null, fire = false;
const dragLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new V(), new V()]), new THREE.LineBasicMaterial({ color: 0x8cf }));
dragLine.frustumCulled = false; dragLine.visible = false; scene.add(dragLine);

function rayBody(b, o, d) {              // distance along the ray to a box/sphere body, or -1
  qc.set(b.quaternion.x, b.quaternion.y, b.quaternion.z, b.quaternion.w).invert();
  const lo = new V(o.x - b.position.x, o.y - b.position.y, o.z - b.position.z).applyQuaternion(qc), ld = new V(d.x, d.y, d.z).applyQuaternion(qc);
  const sh = b.shapes[0], pad = b.ch ? 0.03 : 0;                                       // fat hit boxes on Fred so thin limbs are easy to grab
  if (sh.radius !== undefined) {
    const bq = lo.dot(ld), disc = bq * bq - (lo.lengthSq() - sh.radius * sh.radius); if (disc < 0) return -1;
    const t = -bq - Math.sqrt(disc); return t >= 0 ? t : -1;
  }
  const h = [sh.halfExtents.x + pad, sh.halfExtents.y + pad, sh.halfExtents.z + pad], l = [lo.x, lo.y, lo.z], dd = [ld.x, ld.y, ld.z];
  let t0 = 0, t1 = 1e9;
  for (let a = 0; a < 3; a++) {
    if (Math.abs(dd[a]) < 1e-9) { if (Math.abs(l[a]) > h[a]) return -1; continue; }
    let ta = (-h[a] - l[a]) / dd[a], tb = (h[a] - l[a]) / dd[a]; if (ta > tb) [ta, tb] = [tb, ta];
    t0 = Math.max(t0, ta); t1 = Math.min(t1, tb); if (t0 > t1) return -1;
  }
  return t0;
}
function pick() {
  const o = ray.ray.origin, d = ray.ray.direction; let best = null;
  const test = (b) => { const t = rayBody(b, o, d); if (t >= 0 && (!best || t < best.t)) best = { body: b, t }; };
  for (const ch of live) for (const s of Object.values(ch.segs)) test(s.body);
  for (const p of props) test(p.body);
  if (best) best.point = new V(o.x + d.x * best.t, o.y + d.y * best.t, o.z + d.z * best.t);
  return best;
}
function impulseAt(h, J) {
  const b = h.body, d = ray.ray.direction;
  b.applyImpulse(new CANNON.Vec3(d.x * J, d.y * J, d.z * J), new CANNON.Vec3(h.point.x - b.position.x, h.point.y - b.position.y, h.point.z - b.position.z));
}
function addFx(obj, ms) { scene.add(obj); fxs.push({ obj, until: performance.now() + ms }); }
function fireAt(h) {
  const o = ray.ray.origin, d = ray.ray.direction;
  const from = new V(o.x, o.y, o.z).addScaledVector(d, 0.6).add(new V(0.12, -0.2, 0).applyQuaternion(cam.quaternion));
  const end = h ? h.point : new V(o.x + d.x * 40, o.y + d.y * 40, o.z + d.z * 40);
  addFx(new THREE.Line(new THREE.BufferGeometry().setFromPoints([from, end]), new THREE.LineBasicMaterial({ color: 0xffe2a0 })), 70);
  sfx('gun');
  if (!h) return;
  const sp = new THREE.Mesh(new THREE.SphereGeometry(0.05, 8, 6), new THREE.MeshBasicMaterial({ color: 0xffc060 })); sp.position.copy(end); addFx(sp, 110);
  impulseAt(h, Math.min(45, 8 + 3 * h.body.mass));
  const c = h.body.ch;
  if (c) {
    const part = Object.keys(c.segs).find((k) => c.segs[k].body === h.body);
    damage(c, part === 'head' ? 100 : /^(torso|pelvis)/.test(part) ? 34 : 18, part); hitReact(c, part);
  }
}
function throwProp(kind) {
  const sp = PROPS[kind], d = ray.ray.direction, o = ray.ray.origin, h = pick(), T = (h ? h.t : 6) / sp.v;   // aim so gravity drop is cancelled
  const body = new CANNON.Body({ mass: sp.m, shape: sp.r ? new CANNON.Sphere(sp.r) : new CANNON.Box(new CANNON.Vec3(sp.s / 2, sp.s / 2, sp.s / 2)), material: pmat,
    linearDamping: 0.01, angularDamping: 0.05, collisionFilterGroup: G_PROP, collisionFilterMask: G_GROUND | G_FRED | G_PROP });
  body.position.set(o.x + d.x * 0.8, o.y + d.y * 0.8 - 0.15, o.z + d.z * 0.8);
  body.velocity.set(d.x * sp.v, d.y * sp.v + 0.5 * 9.81 * T, d.z * sp.v);
  body.angularVelocity.set(Math.random() * 4 - 2, Math.random() * 4 - 2, Math.random() * 4 - 2);
  body.addEventListener('collide', (e) => {
    const v = Math.abs(e.contact.getImpactVelocityAlongNormal()); if (v < 2) return;
    sfx('thud', v); if (e.body.ch && v > 4) hitReact(e.body.ch);
  });
  const geo = sp.r ? new THREE.SphereGeometry(sp.r, 20, 14) : new THREE.BoxGeometry(sp.s, sp.s, sp.s);
  const mesh = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: sp.col, roughness: 0.65, flatShading: !sp.r }));
  if (!sp.r) mesh.add(new THREE.LineSegments(new THREE.EdgesGeometry(geo), new THREE.LineBasicMaterial({ color: 0x1a1d22 })));
  scene.add(mesh); world.addBody(body); props.push({ body, mesh });
  if (props.length > 30) removeProp(props.shift());
}
function removeProp(p) { world.removeBody(p.body); scene.remove(p.mesh); p.mesh.geometry.dispose(); }
function clearProps() { props.forEach(removeProp); props.length = 0; drag = null; }

function applyDrag() {                    // spring-damper from the grabbed point on a body to the cursor
  const b = drag.body; if (!b.world) { drag = null; return; }
  const p = b.pointToWorldFrame(drag.local), r = p.vsub(b.position), v = b.velocity.vadd(b.angularVelocity.cross(r));
  const F = new CANNON.Vec3((drag.tgt.x - p.x) * 900 - v.x * 60, (drag.tgt.y - p.y) * 900 - v.y * 60, (drag.tgt.z - p.z) * 900 - v.z * 60);
  const m = F.length(); if (m > 2500) F.scale(2500 / m, F);
  b.applyForce(F, r);
}
function setupPlay() {
  const el = renderer.domElement;
  const aim = (e) => ray.setFromCamera(_ndc.set(e.clientX / innerWidth * 2 - 1, -(e.clientY / innerHeight) * 2 + 1), cam);
  const planeHit = () => {              // cursor ray ∩ plane through the grab point facing the camera
    const n = drag.n, o = ray.ray.origin, d = ray.ray.direction, den = n.dot(d); if (Math.abs(den) < 1e-4) return;
    const t = n.dot(drag.P.clone().sub(o)) / den; drag.tgt.set(o.x + d.x * t, o.y + d.y * t, o.z + d.z * t);
  };
  el.addEventListener('pointerdown', (e) => {
    if (mode !== 'play' || free || e.button !== 0) return;
    aim(e); const h = pick();
    if (e.shiftKey || fire) { fireAt(h); return; }
    if (!h) return;
    impulseAt(h, Math.min(25, 4 + 2.2 * h.body.mass)); sfx('thud', 3);                         // click = poke
    el.setPointerCapture(e.pointerId);                                                          // drag = pull
    drag = { body: h.body, local: h.body.pointToLocalFrame(new CANNON.Vec3(h.point.x, h.point.y, h.point.z)), P: h.point.clone(), tgt: h.point.clone(), n: cam.getWorldDirection(new V()) };
  });
  el.addEventListener('pointermove', (e) => { aim(e); if (drag) planeHit(); });
  el.addEventListener('pointerup', () => (drag = null));
}
function syncPlay() {                     // per frame: prop meshes, drag line, expiring effects
  for (const p of props) { const b = p.body; p.mesh.position.set(b.position.x, b.position.y, b.position.z); p.mesh.quaternion.set(b.quaternion.x, b.quaternion.y, b.quaternion.z, b.quaternion.w); }
  dragLine.visible = !!drag;
  if (drag) { const p = drag.body.pointToWorldFrame(drag.local), a = dragLine.geometry.attributes.position; a.setXYZ(0, p.x, p.y, p.z); a.setXYZ(1, drag.tgt.x, drag.tgt.y, drag.tgt.z); a.needsUpdate = true; }
  const now = performance.now();
  for (let i = fxs.length - 1; i >= 0; i--) if (fxs[i].until < now) { scene.remove(fxs[i].obj); fxs[i].obj.geometry.dispose(); fxs.splice(i, 1); }
}

// ---------- getting back up ----------
// Like GTA V: once the ragdoll has come to rest, the physics hands over to a canned get-up animation, then back to the balance controller.
// Here the animation is procedural: keyframes of joint angles + body orientation are played through forward kinematics, and the body is
// dropped onto the floor every frame so whatever is lowest (hands, knees, toes, back) is what carries him.
//   face down:  lying -> hands under shoulders -> push-up -> knees tucked under -> crouch -> stand
//   face up:    roll over onto his front first, then the same
const GU = { wait: 1.0, intro: 0.45, roll: 0.9, up: 3.1 };
const _Y = new V(0, 1, 0), _X = new V(1, 0, 0), _Z = new V(0, 0, 1);
const wrapA = (a) => Math.atan2(Math.sin(a), Math.cos(a));
const rootQ = (psi, th, tau) => new Q().setFromAxisAngle(_Y, psi).multiply(new Q().setFromAxisAngle(_X, th)).multiply(new Q().setFromAxisAngle(_Y, tau));
// joint angles per key: [pitch, roll] for each joint family (left/right mirror: roll sign flips for the right side)
const J0 = () => ({ torso: [0, 0], head: [0, 0], uarm: [0, 0], farm: [0, 0], thigh: [0, 0], calf: [0, 0], foot: [0, 0] });
const mk = (o) => Object.assign(J0(), o);
const GU_KEYS = [   // [time fraction of the prone part, body pitch, joints]
  [0.00, 1.50, mk({ head: [-0.3, 0], uarm: [0.3, 0.2], farm: [-0.2, 0], foot: [0.4, 0] })],
  [0.14, 1.50, mk({ head: [-0.3, 0], uarm: [-1.45, 0.1], farm: [-1.3, 0], foot: [0.4, 0] })],                       // hands planted by the shoulders
  [0.30, 1.25, mk({ head: [-0.3, 0], uarm: [-1.45, 0.1], farm: [0, 0], torso: [-0.15, 0], foot: [0.4, 0] })],       // push-up
  [0.52, 1.00, mk({ head: [-0.2, 0], uarm: [-1.45, 0.1], thigh: [-1.4, 0.05], calf: [2.3, 0], foot: [0.5, 0], torso: [0.1, 0] })],   // knees pulled under
  [0.76, 0.55, mk({ head: [-0.2, 0], uarm: [-0.7, 0.1], farm: [-0.5, 0], thigh: [-1.45, 0.05], calf: [2.35, 0], foot: [0.35, 0], torso: [0.4, 0] })], // crouch
  [1.00, 0.00, mk({ uarm: [0, 0], farm: [-0.25, 0], calf: [0.12, 0], torso: [0.1, 0] })],                            // stand
];
const ease2 = (u) => 0.45 * u + 0.55 * u * u * (3 - 2 * u);
const _fq = new Q(), _fv = new V();
function fkPose(ch, rq, x, z, ang) {          // joint-space pose -> world pose of every segment, standing on whatever is lowest
  const out = {}, segs = ch.segs, e = new THREE.Euler();
  const root = segs.pelvis; out.pelvis = { p: new V(x, 0, z), q: rq.clone().multiply(root.restQ) };
  for (const sg of Object.values(segs)) {
    if (sg === root) continue;
    const P = out[sg.par.k], con = ch.cons.find((c) => c.bodyB === sg.body);
    const fam = sg.k.replace(/[LR]$/, ''), a = ang[fam] || [0, 0], sd = sg.k.endsWith('R') ? -1 : 1;
    const qd = new Q().setFromEuler(e.set(a[0], 0, a[1] * sd, 'XYZ'));
    const q = P.q.clone().multiply(sg.par.restInv).multiply(qd).multiply(sg.restQ);
    const pa = new V(con.pivotA.x, con.pivotA.y, con.pivotA.z).applyQuaternion(P.q), pb = new V(con.pivotB.x, con.pivotB.y, con.pivotB.z).applyQuaternion(q);
    out[sg.k] = { p: P.p.clone().add(pa).sub(pb), q };
  }
  let lo = 1e9;
  for (const sg of Object.values(segs)) {
    const h = sg.body.shapes[0].halfExtents, o = out[sg.k];
    for (let i = 0; i < 8; i++) { _fv.set(i & 1 ? h.x : -h.x, i & 2 ? h.y : -h.y, i & 4 ? h.z : -h.z).applyQuaternion(o.q); lo = Math.min(lo, o.p.y + _fv.y); }
  }
  for (const k in out) out[k].p.y += 0.01 - lo;
  return out;
}
function guAt(g, k) {                         // keyframe interpolation at animation phase k (0..1) of the prone part
  let i = 0; while (i < GU_KEYS.length - 2 && k > GU_KEYS[i + 1][0]) i++;
  const A = GU_KEYS[i], B = GU_KEYS[i + 1], u = ease2(Math.max(0, Math.min(1, (k - A[0]) / (B[0] - A[0]))));
  const th = A[1] + (B[1] - A[1]) * u, ang = {};
  for (const f in A[2]) ang[f] = [A[2][f][0] + (B[2][f][0] - A[2][f][0]) * u, A[2][f][1] + (B[2][f][1] - A[2][f][1]) * u];
  const kp = (k - 0.52) / 0.48, psi = g.psiP * (1 - ease2(Math.max(0, Math.min(1, kp))));     // turns to face forward while rising from the crouch
  return { th, ang, psi };
}
function startGetUp(ch) {
  const pb = ch.segs.pelvis.body;
  qp.set(pb.quaternion.x, pb.quaternion.y, pb.quaternion.z, pb.quaternion.w).multiply(ch.segs.pelvis.restInv);
  const up = new V(0, 1, 0).applyQuaternion(qp), fw = new V(0, 0, 1).applyQuaternion(qp);
  const supine = fw.y > 0;                     // chest up
  let hx = up.x, hz = up.z; if (Math.hypot(hx, hz) < 0.1) { hx = supine ? -fw.x : fw.x; hz = supine ? -fw.z : fw.z; }   // which way the head points
  const psiS = supine ? Math.atan2(-hx, -hz) : Math.atan2(hx, hz);
  ch.gu = { t0: t, supine, px: pb.position.x, pz: pb.position.z, psiS, psiP: supine ? wrapA(psiS + Math.PI) : psiS,
    from: Object.values(ch.segs).map((s) => ({ p: new V(s.body.position.x, s.body.position.y, s.body.position.z), q: new Q(s.body.quaternion.x, s.body.quaternion.y, s.body.quaternion.z, s.body.quaternion.w) })) };
  ch.dead = false; ch.rx = null; ch.str = 0.5; ch.sw = null;
}
function getupTick(ch) {
  const pb = ch.segs.pelvis.body;
  if (!ch.gu) {
    if (!ch.dead || ch.hp <= 0 || (ch.rx && (ch.rx.name === 'limp' || ch.rx.name === 'writhe' || ch.rx.name === 'taser'))) { ch.still = 0; return; }
    ch.still = pb.velocity.length() < 0.6 ? (ch.still || 0) + DT : 0;
    if (ch.still > GU.wait) startGetUp(ch);
    return;
  }
  const g = ch.gu, tt = t - g.t0, tR = g.supine ? GU.roll : 0, T = GU.intro + tR + GU.up;
  if (tt >= T) { ch.gu = null; ch.str = 1; ch.still = 0; ch.ay = undefined; ch.sw = null; ch.stepCool = 0; for (const j of ch.joints) { j.ax = 0; j.az = 0; } return; }
  let pose, blend = 0;
  const k0 = guAt(g, 0), first = (tt < GU.intro);
  const L = (g.supine ? tt - GU.intro : tt - GU.intro) ;
  if (g.supine && tt < GU.intro + tR) {            // roll onto the front: twist about the long axis, arms already reaching under
    const u = first ? 0 : ease2((tt - GU.intro) / tR), a0 = mk({ head: [-0.3, 0], uarm: [0.3, 0.2], farm: [-0.2, 0], foot: [0.4, 0] }), a1 = k0.ang, ang = {};
    for (const f in a0) ang[f] = [a0[f][0] + (a1[f][0] - a0[f][0]) * u, a0[f][1] + (a1[f][1] - a0[f][1]) * u];
    const q = rootQ(g.psiS, -1.5, Math.PI * u);
    pose = fkPose(ch, q, g.px, g.pz, ang);
    if (first) pose = fkPose(ch, rootQ(g.psiS, -1.5, 0), g.px, g.pz, a0);
  } else {
    const k = Math.max(0, (tt - GU.intro - tR) / GU.up), s = guAt(g, k);
    pose = fkPose(ch, rootQ(s.psi, s.th, 0), g.px, g.pz, s.ang);
  }
  if (first) blend = 1 - ease2(tt / GU.intro);     // settle from wherever he came to rest into the first pose
  Object.values(ch.segs).forEach((sg, i) => {
    const f = g.from[i], tg = pose[sg.k], bd = sg.body;
    const q = blend > 0 ? f.q.clone().slerp(tg.q, 1 - blend) : tg.q, p = blend > 0 ? f.p.clone().lerp(tg.p, 1 - blend) : tg.p;
    bd.position.set(p.x, p.y, p.z); bd.quaternion.set(q.x, q.y, q.z, q.w); bd.velocity.setZero(); bd.angularVelocity.setZero();
  });
  ch.str = 0.5 + 0.5 * Math.min(1, tt / T);
}
function reviveAndGetUp(ch) { if (ch.gu) return; if (ch.hp <= 0) ch.hp = 60; ch.dead = true; ch.rx = null; ch.still = GU.wait; }

// ---------- playroom UI ----------
const SPEEDS = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4];
const fmtSpeed = () => (speed < 1 ? '1/' + Math.round(1 / speed) : speed) + 'x';
function setSpeed(v) { speed = v; flash('speed ' + fmtSpeed()); }
function nudgeSpeed(d) { const i = SPEEDS.reduce((b, s, k) => (Math.abs(Math.log(s / speed)) < Math.abs(Math.log(SPEEDS[b] / speed)) ? k : b), 0); setSpeed(SPEEDS[Math.max(0, Math.min(SPEEDS.length - 1, i + d))]); }
function resetPlay() { const c = chars[0]; drag = null; c.gu = null; c.still = 0; resetChar(c, playBrain, -laneX(0)); }
function makePlayBrain() {
  const b = new Brain(); b.w.fill(0);
  GENES.forEach((g, i) => (b.g[i] = PLAY_GENES[i] ?? g[1]));
  return b;
}
function buildPlayUI() {
  const btn = (a, v, l) => `<button data-${a}="${v}">${l ?? v}</button>`;
  $('playui').innerHTML =
    `<div class="row" id="rx">${['balance', ...Object.keys(RX)].map((n) => btn('r', n)).join('')}</div>` +
    `<div class="row" id="pp">${['ball', 'box', 'crate'].map((n) => btn('p', n)).join('')}${btn('p', 'clear')}</div>` +
    `<div class="row" id="sm">${btn('v', 0.0625, '1/16')}${btn('v', 0.25, '1/4')}${btn('v', 1, '1x')}<button id="fire" title="clicks shoot (or hold shift)">fire</button><button id="up" title="U">get up</button><button id="rst" title="R">reset</button></div>`;
  $('rx').onclick = (e) => { if (e.target.dataset.r) setReact(live[0], e.target.dataset.r); };
  $('pp').onclick = (e) => { const k = e.target.dataset.p; if (k === 'clear') clearProps(); else if (k) throwProp(k); };
  $('sm').onclick = (e) => { if (e.target.dataset.v) setSpeed(+e.target.dataset.v); };
  $('fire').onclick = () => { fire = !fire; $('fire').style.borderColor = fire ? '#f96' : ''; };
  $('rst').onclick = resetPlay;
  $('up').onclick = () => { const c = live[0]; if (c.dead || c.hp <= 0) reviveAndGetUp(c); };
}
const hintText = () => (mode === 'play'
  ? 'click poke · drag pull · shift+click shoot · 1/2/3 throw · [ ] slow-mo · space pause · R reset · U get up · X stop · M mute · H hide · C freecam · right-drag orbit'
  : 'C freecam · H hide ui · space pause · P proxies · B mode · G shove');
function playHud() {
  const c = live[0];
  return `<div>${c.gu ? 'getting up' : c.dead ? 'down' : c.rx ? c.rx.name : c.sw ? 'stepping' : 'standing'} · props ${props.length}</div>`;
}

// ---------- main loop ----------
let last = performance.now(), acc = 0, hudT = 0;
function frame(now) {
  requestAnimationFrame(frame);
  const dtReal = Math.min((now - last) / 1000, 0.1); last = now;
  acc = Math.min(acc + dtReal * speed, 1);
  const t0 = performance.now();
  while (!paused && acc >= DT && performance.now() - t0 < 14) { step(); acc -= DT; }
  live.forEach(poseChar); syncPlay();
  const leader = live.reduce((a, b) => (b.fit > a.fit ? b : a), live[0]);
  if (free) moveFree(dtReal);
  else {
    const lp = leader.segs.pelvis.body.position;
    const dz = (lp.z - ctl.target.z) * 0.06, dx = (lp.x - ctl.target.x) * 0.06;
    ctl.target.z += dz; ctl.target.x += dx; cam.position.z += dz; cam.position.x += dx;
    ctl.update();
  }
  if (now - hudT > 150) { hudT = now; drawHud(leader); }
  renderer.render(scene, cam);
}