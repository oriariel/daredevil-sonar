// Daredevil live visualiser.  Plain ES module, no build step.
// Data arrives as JSON over the server's WebSocket (/ws) at the chirp rate (25 Hz).

const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const C = {
  s1: css('--series-1'), s2: css('--series-2'), s3: css('--series-3'), s4: css('--series-4'),
  s5: css('--series-5'), s6: css('--series-6'), s7: css('--series-7'),
  crit: css('--critical'), warn: css('--warning'), good: css('--good'),
  text: css('--text-primary'), text2: css('--text-secondary'), grid: css('--grid'), axis: css('--axis'),
  surf: css('--surface-1'),
};
const MAX_R = 4.0;
const HIST = 250;                 // 10 s of frames
const $ = (id) => document.getElementById(id);
const fmtM = (v) => (v == null ? '--' : v.toFixed(2) + ' m');

const st = {
  last: null, map: null, hello: null, testLocal: null, bmode: 'abs',
  hist: [],                       // per-frame {abs:[2][R], diff, dl, dr, df, t}
  lat: [],                        // latency dicts
  events: [], connected: false, fps: 0, frames: 0, lastFpsT: performance.now(),
  dirty: false, lastAck: 0,
};

// ------------------------------------------------------------------ socket
let ws = null;
function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.onopen = () => { st.connected = true; };
  ws.onclose = () => { st.connected = false; setTimeout(connect, 1000); };
  ws.onmessage = (ev) => {
    let m;
    try { m = JSON.parse(ev.data); } catch { return; }
    if (m.type === 'state') onState(m);
    else if (m.type === 'map') st.map = m;
    else if (m.type === 'hello') st.hello = m;
    else if (m.type === 'event') onEvent(m);
  };
}
connect();

function onState(s) {
  st.last = s;
  st.frames++;
  const p = s.profiles;
  st.hist.push({ abs: p.abs, diff: p.diff, dl: s.fused.d_left, dr: s.fused.d_right, df: s.fused.d_front });
  if (st.hist.length > HIST) st.hist.shift();
  st.lat.push(s.latency);
  if (st.lat.length > HIST) st.lat.shift();
  st.dirty = true;
}

function onEvent(e) {
  const names = { 1: 'MARK', 2: 'START', 3: 'STOP', 4: 'TEST', 5: 'NOTE' };
  const t = new Date().toLocaleTimeString();
  st.events.unshift(`${t}  ${names[e.code] || e.code}${e.value ? ' #' + e.value : ''} ${e.text || ''}`);
  st.events = st.events.slice(0, 40);
}

// ------------------------------------------------------------- canvas util
function fit(canvas) {
  const r = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(10, Math.round(r.width * dpr)), h = Math.max(10, Math.round(r.height * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: r.width, h: r.height };
}

function axes(ctx, x0, y0, w, h, xTicks, yTicks, xl, yl) {
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1; ctx.fillStyle = C.text2; ctx.font = '11px system-ui';
  for (const [v, px] of yTicks) {
    ctx.beginPath(); ctx.moveTo(x0, px + 0.5); ctx.lineTo(x0 + w, px + 0.5); ctx.stroke();
    ctx.textAlign = 'right'; ctx.fillText(v, x0 - 4, px + 4);
  }
  ctx.textAlign = 'center';
  for (const [v, px] of xTicks) ctx.fillText(v, px, y0 + h + 13);
  ctx.strokeStyle = C.axis; ctx.beginPath(); ctx.moveTo(x0, y0 + h + 0.5); ctx.lineTo(x0 + w, y0 + h + 0.5); ctx.stroke();
  if (xl) { ctx.textAlign = 'right'; ctx.fillText(xl, x0 + w, y0 + h + 26); }
  if (yl) { ctx.save(); ctx.translate(10, y0 + h / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.fillText(yl, 0, 0); ctx.restore(); }
}

// ------------------------------------------------------------------ A-scan
const AS = { pad: { l: 40, r: 10, t: 6, b: 30 } };
function drawAscan() {
  const cv = $('ascan'); const { ctx, w, h } = fit(cv);
  ctx.clearRect(0, 0, w, h);
  const s = st.last; if (!s) return;
  const P = AS.pad, pw = w - P.l - P.r, ph = h - P.t - P.b;
  const X = (r) => P.l + (r / MAX_R) * pw, Y = (db) => P.t + ph - (Math.min(db, 60) / 60) * ph;
  AS.X = X; AS.pw = pw; AS.P = P;
  // learned clutter bands (context, recessive)
  ctx.fillStyle = 'rgba(255,255,255,0.06)';
  for (const r of s.clutter || []) if (r < MAX_R) ctx.fillRect(X(r - 0.0125), P.t, Math.max(1, X(0.025) - X(0)), ph);
  axes(ctx, P.l, P.t, pw, ph, [0, 1, 2, 3, 4].map((v) => [v + ' m', X(v)]), [0, 20, 40, 60].map((v) => [v, Y(v)]), 'range', 'dB');
  const bin = s.profiles.bin_m;
  const cols = [C.s1, C.s2];
  for (let ch = 0; ch < 2; ch++) {
    const a = s.profiles.abs[ch];
    ctx.strokeStyle = cols[ch]; ctx.lineWidth = 2; ctx.lineJoin = 'round'; ctx.beginPath();
    a.forEach((v, i) => { const x = X((i + 0.5) * bin), y = Y(v); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke();
  }
  // CFAR peaks: hollow markers with a surface ring so they read over the lines
  for (let ch = 0; ch < 2; ch++) for (const [r, db] of s.peaks[ch] || []) {
    if (r > MAX_R) continue;
    ctx.beginPath(); ctx.arc(X(r), Y(db), 4.5, 0, 2 * Math.PI);
    ctx.lineWidth = 4; ctx.strokeStyle = C.surf; ctx.stroke();
    ctx.lineWidth = 2; ctx.strokeStyle = cols[ch]; ctx.stroke();
  }
  const f = s.fused;
  const mark = (v, col, label, row) => {
    if (v == null || v > MAX_R) return;
    ctx.setLineDash([5, 4]); ctx.strokeStyle = col; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(X(v), P.t); ctx.lineTo(X(v), P.t + ph); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = C.text; ctx.font = '11px system-ui'; ctx.textAlign = 'left';
    ctx.fillText(label, X(v) + 4, P.t + 12 + 13 * row);
  };
  mark(f.d_left, C.s1, 'left', 0); mark(f.d_right, C.s2, 'right', 1); mark(f.d_front, f.alert ? C.crit : C.s3, 'front', 2);
}
hoverTip('ascan', 'ascanTip', (x) => {
  const s = st.last; if (!s || !AS.X) return null;
  const r = ((x - AS.P.l) / AS.pw) * MAX_R; if (r < 0 || r > MAX_R) return null;
  const k = Math.min(s.profiles.abs[0].length - 1, Math.max(0, Math.floor(r / s.profiles.bin_m)));
  return `range ${r.toFixed(2)} m · left mic ${s.profiles.abs[0][k]} dB · right mic ${s.profiles.abs[1][k]} dB`;
});

// ------------------------------------------------------------------ B-scan
const RAMP = ['#0e3d7e', '#0f4a96', '#1757ac', '#1b64be', '#2370cd', '#257de0', '#338ced', '#519ced', '#6aabf1', '#84b9f3', '#9dc8f7', '#b6d5f8', '#cce3fd'];
const rampRGB = RAMP.map((h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)));
const BS = { pad: { l: 40, r: 10, t: 6, b: 30 } };
let bImg = null;
function drawBscan() {
  const cv = $('bscan'); const { ctx, w, h } = fit(cv);
  ctx.clearRect(0, 0, w, h);
  if (!st.hist.length) return;
  const P = BS.pad, pw = w - P.l - P.r, ph = h - P.t - P.b;
  BS.P = P; BS.pw = pw; BS.ph = ph;
  const R = st.hist[st.hist.length - 1].abs[0].length;
  if (!bImg || bImg.width !== HIST || bImg.height !== R) bImg = new ImageData(HIST, R);
  const d = bImg.data; d.fill(0);
  const off = HIST - st.hist.length;
  const ceil = st.bmode === 'abs' ? 50 : 25;
  st.hist.forEach((f, i) => {
    const src = st.bmode === 'abs' ? f.abs : f.diff;
    for (let k = 0; k < R; k++) {
      const v = Math.max(src[0][k], src[1][k]);
      const y = R - 1 - k, o = (y * HIST + off + i) * 4;
      if (v <= 1) { d[o] = 25; d[o + 1] = 25; d[o + 2] = 25; d[o + 3] = 255; continue; }   // surface = "near zero"
      const c = rampRGB[Math.min(RAMP.length - 1, Math.floor((v / ceil) * RAMP.length))];
      d[o] = c[0]; d[o + 1] = c[1]; d[o + 2] = c[2]; d[o + 3] = 255;
    }
  });
  const tmp = document.createElement('canvas'); tmp.width = HIST; tmp.height = R;
  tmp.getContext('2d').putImageData(bImg, 0, 0);
  ctx.imageSmoothingEnabled = false;
  const rMax = R * (st.last ? st.last.profiles.bin_m : 0.025);
  ctx.drawImage(tmp, P.l, P.t, pw, ph);
  const Y = (r) => P.t + ph - (r / rMax) * ph;
  const X = (i) => P.l + ((off + i + 0.5) / HIST) * pw;
  axes(ctx, P.l, P.t, pw, ph, [[-10, 0], [-5, 0.5], [0, 1]].map(([v, fr]) => [v + ' s', P.l + fr * pw]),
       [0, 1, 2, 3, 4].map((v) => [v, Y(v)]), 'time', 'range (m)');
  for (const [key, col] of [['dl', C.s1], ['dr', C.s2], ['df', C.s3]]) {
    ctx.strokeStyle = col; ctx.lineWidth = 2; ctx.beginPath(); let pen = false;
    st.hist.forEach((f, i) => {
      const v = f[key];
      if (v == null || v > rMax) { pen = false; return; }
      pen ? ctx.lineTo(X(i), Y(v)) : ctx.moveTo(X(i), Y(v)); pen = true;
    });
    ctx.stroke();
  }
}
hoverTip('bscan', 'bscanTip', (x, y) => {
  if (!BS.P || !st.hist.length) return null;
  const fr = (x - BS.P.l) / BS.pw; if (fr < 0 || fr > 1) return null;
  const i = Math.floor(fr * HIST) - (HIST - st.hist.length); if (i < 0 || i >= st.hist.length) return null;
  const f = st.hist[i]; const R = f.abs[0].length;
  const r = ((BS.P.t + BS.ph - y) / BS.ph) * R * 0.025; if (r < 0) return null;
  const k = Math.min(R - 1, Math.floor(r / 0.025));
  const src = st.bmode === 'abs' ? f.abs : f.diff;
  return `t ${((fr - 1) * 10).toFixed(1)} s · ${r.toFixed(2)} m · ${Math.max(src[0][k], src[1][k])} dB · L ${fmtM(f.dl)} R ${fmtM(f.dr)} F ${fmtM(f.df)}`;
});
document.querySelectorAll('.seg button').forEach((b) => b.addEventListener('click', () => {
  document.querySelectorAll('.seg button').forEach((x) => x.classList.toggle('on', x === b));
  st.bmode = b.dataset.b; st.dirty = true;
}));

// ----------------------------------------------------------------- latency
const LAT = [
  ['capture_buffering_ms', 'audio buffering (phone)', C.s1], ['network_ms', 'network (Wi-Fi)', C.s2],
  ['queue_ms', 'server queue', C.s3], ['matched_filter_ms', 'matched filter / FFT', C.s4],
  ['neural_ms', 'neural inference', C.s5], ['filter_ms', 'filter update', C.s6], ['viz_ms', 'visualiser', C.s7],
];
const median = (a) => { if (!a.length) return null; const b = [...a].sort((x, y) => x - y); return b[Math.floor(b.length / 2)]; };
const pct = (a, q) => { if (!a.length) return null; const b = [...a].sort((x, y) => x - y); return b[Math.min(b.length - 1, Math.floor(q * b.length))]; };
let latSegs = [];
function drawLatency() {
  const cv = $('lat'); const { ctx, w, h } = fit(cv);
  ctx.clearRect(0, 0, w, h);
  const rows = LAT.map(([k, name, col]) => {
    const v = st.lat.map((l) => l[k]).filter((x) => x != null && isFinite(x));
    return { k, name, col, p50: median(v), p95: pct(v, 0.95) };
  });
  const est = st.lat.map((l) => l.estimator_ms).filter((x) => x != null);
  const total = rows.reduce((a, r) => a + (r.p50 || 0), 0) + (median(est) || 0);
  const scale = (w - 20) / Math.max(total, 1);
  let x = 10; latSegs = [];
  for (const r of rows) {
    if (!r.p50) continue;
    const ww = Math.max(2, r.p50 * scale);
    ctx.fillStyle = r.col; ctx.fillRect(x, 10, Math.max(1, ww - 2), 26);   // 2px surface gap between segments
    if (ww > 44) { ctx.fillStyle = '#fff'; ctx.font = '11px system-ui'; ctx.textAlign = 'left'; ctx.fillText(r.p50.toFixed(1) + ' ms', x + 4, 27); }
    latSegs.push([x, x + ww, r]); x += ww;
  }
  ctx.fillStyle = C.text2; ctx.font = '11px system-ui'; ctx.textAlign = 'left';
  const acw = median(st.lat.map((l) => l.acoustic_window_ms).filter((v) => v != null));
  ctx.fillText(`echo -> screen ≈ ${total.toFixed(1)} ms  (+ acoustic window ${acw ? acw.toFixed(1) : '--'} ms: chirp + flight time to max range)`, 10, 56);
  let html = '<tr><th>stage</th><th>p50 ms</th><th>p95 ms</th></tr>';
  for (const r of rows) html += `<tr><td><i class="k" style="background:${r.col}"></i>${r.name}</td><td>${r.p50 == null ? 'n/a' : r.p50.toFixed(2)}</td><td>${r.p95 == null ? 'n/a' : r.p95.toFixed(2)}</td></tr>`;
  html += `<tr><td><i class="k" style="background:transparent"></i>classical estimator</td><td>${median(est)?.toFixed(2) ?? 'n/a'}</td><td>${pct(est, 0.95)?.toFixed(2) ?? 'n/a'}</td></tr>`;
  html += `<tr class="total"><td>total (echo -> screen)</td><td>${total.toFixed(1)}</td><td></td></tr>`;
  $('latTable').innerHTML = html;
}
hoverTip('lat', 'latTip', (x) => {
  for (const [a, b, r] of latSegs) if (x >= a && x <= b) return `${r.name}: p50 ${r.p50.toFixed(2)} ms · p95 ${r.p95.toFixed(2)} ms`;
  return null;
});

// --------------------------------------------------------------------- map
function drawMap() {
  const cv = $('map'); const { ctx, w, h } = fit(cv);
  ctx.clearRect(0, 0, w, h);
  const m = st.map; if (!m || !m.trail.length) { ctx.fillStyle = C.text2; ctx.fillText('walk to build the map', 10, 20); return; }
  const pts = [...m.trail, ...m.left, ...m.right];
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of pts) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const sc = Math.min((w - 20) / Math.max(x1 - x0, 2), (h - 20) / Math.max(y1 - y0, 2));
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  const P = ([x, y]) => [w / 2 + (x - cx) * sc, h / 2 - (y - cy) * sc];
  // 1 m scale bar
  ctx.strokeStyle = C.text2; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(10, 12); ctx.lineTo(10 + sc, 12); ctx.stroke();
  ctx.fillStyle = C.text2; ctx.font = '11px system-ui'; ctx.textAlign = 'left'; ctx.fillText('1 m', 14 + sc, 16);
  ctx.strokeStyle = '#555'; ctx.lineWidth = 2; ctx.beginPath();
  m.trail.forEach((p, i) => { const [x, y] = P(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
  for (const [k, col] of [['left', C.s1], ['right', C.s2], ['front', C.s3]]) {
    ctx.fillStyle = col;
    for (const p of m[k]) { const [x, y] = P(p); ctx.fillRect(x - 1.5, y - 1.5, 3, 3); }
  }
  if (st.last) {
    const [x, y] = P([st.last.pose.x, st.last.pose.y]); const hd = st.last.pose.heading;
    ctx.fillStyle = C.text; ctx.beginPath(); ctx.arc(x, y, 4, 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = C.text; ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + 14 * Math.cos(hd), y - 14 * Math.sin(hd)); ctx.stroke();
  }
}

// --------------------------------------------------------- readouts/status
function updateText() {
  const s = st.last; if (!s) return;
  const f = s.fused;
  $('vLeft').textContent = fmtM(f.d_left);
  $('vRight').textContent = fmtM(f.d_right);
  $('sLeft').textContent = f.d_left == null ? 'no wall' : `± ${(f.sigma_left * 100).toFixed(1)} cm`;
  $('sRight').textContent = f.d_right == null ? 'no wall' : `± ${(f.sigma_right * 100).toFixed(1)} cm`;
  $('vFront').textContent = f.d_front == null ? 'CLEAR' : fmtM(f.d_front);
  $('sFront').textContent = f.d_front == null ? '> 3.8 m / no reflector' : `± ${((f.sigma_front || 0) * 100).toFixed(1)} cm · closing ${f.closing_speed.toFixed(2)} m/s`;
  $('vWidth').textContent = fmtM(f.width);
  $('vSpeed').textContent = s.imu.speed.toFixed(2) + ' m/s';
  $('vTtc').textContent = f.ttc == null ? '--' : f.ttc.toFixed(1) + ' s';
  $('vMode').textContent = s.mode;
  $('alert').classList.toggle('hidden', !f.alert);
  document.querySelector('.tile.front').classList.toggle('alerting', !!f.alert);
  if (f.alert) $('alertText').textContent = `OBSTACLE AHEAD  ${fmtM(f.d_front)}${f.ttc ? '  ·  contact in ' + f.ttc.toFixed(1) + ' s' : ''}`;
  const test = st.testLocal ?? s.test;
  $('testBadge').classList.toggle('hidden', !test);
  const names = { 1: 'TEST 1 · corridor walk', 2: 'TEST 2 · door / doorway', 3: 'TEST 3 · dynamic obstacle, dark' };
  $('testBadge').textContent = names[test] || `TEST ${test}`;
  const ss = s.stats, h = st.hello || {};
  const pill = (k, v, ok) => `<span class="pill ${ok === true ? 'ok' : ok === false ? 'bad' : ''}">${k} <b>${v}</b></span>`;
  $('pills').innerHTML = [
    pill('server', st.connected ? 'connected' : 'offline', st.connected),
    pill('phone', h.model || '?'), pill('camera', h.mode === 'collect' ? 'ON (collect)' : 'OFF', h.mode !== 'collect'),
    pill('rate', st.fps.toFixed(0) + ' Hz'), pill('lock', s.lock_db + ' dB', s.lock_db > 18),
    pill('tx', s.emitter), pill('DP supp.', s.dp_suppression_db.map((x) => x.toFixed(0)).join('/') + ' dB'),
    pill('landscape', s.imu.landscape ? 'yes' : 'NO', s.imu.landscape),
    pill('clock', ss.clock_valid ? (ss.clock_rtt_ms ?? 0).toFixed(1) + ' ms RTT' : 'no sync', !!ss.clock_valid),
    pill('loss', ss.seq_gaps), pill('marks', s.marks),
  ].join('');
  $('warnings').innerHTML = (s.warnings.length ? s.warnings : ['all systems nominal']).map(
    (w) => `<li class="${s.warnings.length ? '' : 'okmsg'}">${w}</li>`).join('');
  $('events').innerHTML = st.events.map((e) => `<li>${e}</li>`).join('');
}

// ------------------------------------------------------------------ hover
function hoverTip(canvasId, tipId, fn) {
  const cv = $(canvasId), tip = $(tipId);
  cv.addEventListener('mousemove', (e) => {
    const r = cv.getBoundingClientRect(); const x = e.clientX - r.left, y = e.clientY - r.top;
    const text = fn(x, y);
    if (!text) { tip.classList.add('hidden'); return; }
    tip.textContent = text; tip.classList.remove('hidden');
    tip.style.left = Math.min(x + 12, r.width - tip.offsetWidth - 4) + 'px'; tip.style.top = Math.max(0, y - 28) + 'px';
  });
  cv.addEventListener('mouseleave', () => tip.classList.add('hidden'));
}

// --------------------------------------------------------------------- 3D
let three = null;
async function init3d() {
  let THREE = null;
  for (const url of ['./vendor/three.module.min.js', 'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.min.js',
    'https://unpkg.com/three@0.160.0/build/three.module.min.js']) {
    try { THREE = await import(url); break; } catch (e) { /* try next */ }
  }
  const box = $('view3d');
  if (!THREE) { $('view3dMsg').textContent = '3D view unavailable (Three.js could not be loaded: no internet and no web/vendor copy). All 2D panels keep working.'; return; }
  $('view3dMsg').remove();
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio || 1);
  box.appendChild(renderer.domElement);
  const scene = new THREE.Scene(); scene.background = new THREE.Color(0x111111);
  const cam = new THREE.PerspectiveCamera(55, 1, 0.05, 50);
  scene.add(new THREE.AmbientLight(0xffffff, 0.7));
  const dl = new THREE.DirectionalLight(0xffffff, 0.8); dl.position.set(2, 4, 3); scene.add(dl);
  // Three.js frame: X right, Y up, -Z forward.  Phone at the origin (chest height).
  const H = 1.25;
  const grid = new THREE.GridHelper(10, 20, 0x3a3a3a, 0x262626); grid.position.set(0, -H, -3); scene.add(grid);
  const mat = (hex, op) => new THREE.MeshStandardMaterial({ color: hex, transparent: true, opacity: op, side: THREE.DoubleSide, depthWrite: false });
  const wallGeo = new THREE.PlaneGeometry(6, 2.4);
  const left = new THREE.Mesh(wallGeo, mat(C.s1, 0.35)); left.rotation.y = Math.PI / 2; scene.add(left);
  const right = new THREE.Mesh(wallGeo, mat(C.s2, 0.35)); right.rotation.y = Math.PI / 2; scene.add(right);
  const edge = (col) => { const g = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, -H, 1), new THREE.Vector3(0, -H, -5)]);
    return new THREE.Line(g, new THREE.LineBasicMaterial({ color: col })); };
  const lEdge = edge(C.s1), rEdge = edge(C.s2); scene.add(lEdge, rEdge);
  const front = new THREE.Mesh(new THREE.PlaneGeometry(1.0, 1.9), mat(C.s3, 0.55)); scene.add(front);
  const phone = new THREE.Mesh(new THREE.BoxGeometry(0.15, 0.072, 0.009), new THREE.MeshStandardMaterial({ color: 0x222222, metalness: 0.4 }));
  const tape = new THREE.Mesh(new THREE.BoxGeometry(0.03, 0.03, 0.002), new THREE.MeshStandardMaterial({ color: 0x000000 }));
  tape.position.set(0.04, 0.012, -0.0055); phone.add(tape);
  scene.add(phone);
  const user = new THREE.Mesh(new THREE.CylinderGeometry(0.18, 0.18, 1.7, 24), mat('#666666', 0.15)); user.position.set(0, -H + 0.85, 0.45); scene.add(user);
  // echo detections
  const echoGeo = new THREE.SphereGeometry(0.035, 10, 8);
  const echoPool = []; for (let i = 0; i < 24; i++) { const m = new THREE.Mesh(echoGeo, new THREE.MeshBasicMaterial({ color: 0xffffff })); m.visible = false; scene.add(m); echoPool.push(m); }
  // range rings on the floor
  for (const r of [1, 2, 3]) {
    const ring = new THREE.Mesh(new THREE.RingGeometry(r - 0.005, r + 0.005, 64, 1, Math.PI * 0.0, Math.PI), new THREE.MeshBasicMaterial({ color: 0x444444, side: THREE.DoubleSide }));
    ring.rotation.x = -Math.PI / 2; ring.position.y = -H + 0.002; scene.add(ring);
  }
  // simple orbit control
  const orb = { az: 0.55, el: 0.5, dist: 4.2, target: new THREE.Vector3(0, -0.4, -1.4) };
  let drag = null;
  box.addEventListener('pointerdown', (e) => { drag = [e.clientX, e.clientY]; box.setPointerCapture(e.pointerId); });
  box.addEventListener('pointerup', () => { drag = null; });
  box.addEventListener('pointermove', (e) => { if (!drag) return; orb.az -= (e.clientX - drag[0]) * 0.005; orb.el = Math.min(1.45, Math.max(0.05, orb.el + (e.clientY - drag[1]) * 0.005)); drag = [e.clientX, e.clientY]; });
  box.addEventListener('wheel', (e) => { e.preventDefault(); orb.dist = Math.min(15, Math.max(1.2, orb.dist * (1 + e.deltaY * 0.001))); }, { passive: false });
  three = { THREE, renderer, scene, cam, left, right, lEdge, rEdge, front, phone, echoPool, orb, box, H, mat };
}

function update3d() {
  if (!three) return;
  const { THREE, renderer, scene, cam, left, right, lEdge, rEdge, front, phone, echoPool, orb, box, H } = three;
  const w = box.clientWidth, h = box.clientHeight;
  if (renderer.domElement.width !== Math.round(w * renderer.getPixelRatio())) { renderer.setSize(w, h, false); renderer.domElement.style.width = '100%'; renderer.domElement.style.height = '100%'; }
  cam.aspect = w / h; cam.updateProjectionMatrix();
  cam.position.set(orb.target.x + orb.dist * Math.sin(orb.az) * Math.cos(orb.el), orb.target.y + orb.dist * Math.sin(orb.el),
    orb.target.z + orb.dist * Math.cos(orb.az) * Math.cos(orb.el));
  cam.lookAt(orb.target);
  const s = st.last;
  if (s) {
    const f = s.fused;
    const yMid = -H + 1.2;
    left.visible = lEdge.visible = f.d_left != null; right.visible = rEdge.visible = f.d_right != null;
    if (f.d_left != null) { left.position.set(-f.d_left, yMid, -2); lEdge.position.x = -f.d_left; left.material.opacity = 0.18 + 0.3 * Math.max(0, 1 - (f.sigma_left || 0.1) / 0.15); }
    if (f.d_right != null) { right.position.set(f.d_right, yMid, -2); rEdge.position.x = f.d_right; right.material.opacity = 0.18 + 0.3 * Math.max(0, 1 - (f.sigma_right || 0.1) / 0.15); }
    front.visible = f.d_front != null;
    if (f.d_front != null) { front.position.set(0, -H + 0.95, -f.d_front); front.material.color.set(f.alert ? C.crit : C.s3); }
    // phone attitude from the gravity vector (device axes -> body: x_dev=up, y_dev=left, z_dev=back)
    const g = s.imu.g, sg = s.imu.top_left ? 1 : -1;
    const up = new THREE.Vector3(-sg * g[1], sg * g[0], g[2]).normalize();   // three: X right, Y up, Z back
    phone.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), up).invert();
    let i = 0;
    for (const d of s.detections) {
      if (i >= echoPool.length) break;
      const m = echoPool[i++]; m.visible = true;
      const col = d.cls === 'left' ? C.s1 : d.cls === 'right' ? C.s2 : '#dddddd';
      m.material.color.set(col);
      if (d.cls === 'left') m.position.set(-d.d, 0, -0.1);
      else if (d.cls === 'right') m.position.set(d.d, 0, -0.1);
      else m.position.set(0, 0.25, -d.d);
      m.scale.setScalar(0.6 + Math.min(1, d.db / 40));
    }
    for (; i < echoPool.length; i++) echoPool[i].visible = false;
  }
  renderer.render(scene, cam);
}

// ------------------------------------------------------------------ keys
window.addEventListener('keydown', (e) => {
  if (e.key >= '0' && e.key <= '3') { st.testLocal = e.key === '0' ? 0 : +e.key; st.dirty = true; }
  if (e.key === 'm' || e.key === 'M') { if (ws && ws.readyState === 1) ws.send(JSON.stringify({ type: 'reset_map' })); }
});

// ------------------------------------------------------------------- loop
function frame() {
  const now = performance.now();
  if (now - st.lastFpsT > 1000) { st.fps = (st.frames * 1000) / (now - st.lastFpsT); st.frames = 0; st.lastFpsT = now; }
  if (st.dirty) {
    st.dirty = false;
    updateText(); drawAscan(); drawBscan(); drawLatency(); drawMap();
    // acknowledge the painted state so the server can audit visualiser latency (5 Hz)
    if (st.last && ws && ws.readyState === 1 && now - st.lastAck > 200) {
      st.lastAck = now;
      ws.send(JSON.stringify({ type: 'ack', frame: st.last.frame, t_server_ns: st.last.t_server_ns, t_render_ms: Date.now() }));
    }
  }
  update3d();
  requestAnimationFrame(frame);
}
init3d().finally(() => requestAnimationFrame(frame));
window.addEventListener('resize', () => { st.dirty = true; });
