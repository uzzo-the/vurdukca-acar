// Camera tracking, shared by index.html (the whole boxer) and eldiven.html (one hand). Needs WebGPU: everything runs on the graphics card.
// The picture goes from the camera to the card and is shrunk there; only the answers come back.
const TAKIP = (() => {
  const LITE = 'https://cdn.jsdelivr.net/npm/@litertjs/core@2.6.0/', HUB = 'https://huggingface.co/litert-community/', GW = 64, GH = 48;   // GW x GH: the nearness map
  // Phones: two of these models take ten times too long there and freeze the picture. They get a small one of the same family, see light(). Safari on the iPhone manages the big ones.
  const LIGHT = matchMedia('(pointer: coarse)').matches && !(/Apple/.test(navigator.vendor || '') && /Version\/.*Safari/.test(navigator.userAgent));
  // points: 133 points of the body. small: the first 17 of them. nearness: how near each spot is. hand: Google's palm finder and its 21 points in space, two models in one file.
  const FILES = {
    points: [HUB + 'RTMW-m-WholeBody-LiteRT/resolve/6f5203e1719985be16e9ec8c1929968722d0b2ed/rtmw_fp16.tflite', 66.1e6],
    small: [HUB + 'RTMPose-s-LiteRT/resolve/9a51727438c2630ce0f07eb436a0d5df5d23afcd/rtmpose_s_fp16.tflite', 11.2e6],
    nearness: [HUB + 'MiDaS-small/resolve/60029dd423757afaed8f7a38fb4042b105ca1f6e/midas_small_256_fp16.tflite', 33.5e6],
    hand: ['https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task', 7.8e6] };

  const SHRINK = `
@group(0) @binding(0) var img: texture_external; @group(0) @binding(1) var smp: sampler;
@group(0) @binding(2) var<storage, read_write> out: array<f32>; @group(0) @binding(3) var<uniform> box: array<vec4f, 2>;
override wide: u32 = 224u;
fn seen(p: vec2f) -> vec3f { return textureSampleBaseClampToEdge(img, smp, p).rgb * f32(all(p >= vec2f(0)) && all(p <= vec2f(1))); }
fn spot(at: vec2u, i: u32) -> vec2f { return vec2f(at) + (vec2f(vec2u(i % 4u, i / 4u)) + .5) / 4.; }
fn look(at: vec2u) -> vec3f { var c = vec3f(0); for (var i = 0u; i < 16u; i++) { c += seen((spot(at, i) - box[0].xy) / box[0].zw); } return c / 16.; }   // box: where the picture lies in the model's view
@compute @workgroup_size(8, 8) fn points(@builtin(global_invocation_id) id: vec3u) { let c = (look(id.xy) * 255. - vec3f(123.675, 116.28, 103.53)) / vec3f(58.395, 57.12, 57.375); for (var k = 0u; k < 3u; k++) { out[(k * 256u + id.y) * 192u + id.x] = c[k]; } }
@compute @workgroup_size(8, 8) fn nearness(@builtin(global_invocation_id) id: vec3u) { let c = (look(id.xy) - vec3f(.485, .456, .406)) / vec3f(.229, .224, .225); for (var k = 0u; k < 3u; k++) { out[(id.y * 256u + id.x) * 3u + k] = c[k]; } }
// A turned square of the picture. box: its centre, its x axis, its y axis.
@compute @workgroup_size(8, 8) fn cut(@builtin(global_invocation_id) id: vec3u) { var c = vec3f(0); for (var i = 0u; i < 16u; i++) { let q = spot(id.xy, i) / f32(wide) - .5; c += seen(box[0].xy + box[0].zw * q.x + box[1].xy * q.y); }
  for (var k = 0u; k < 3u; k++) { out[(id.y * wide + id.x) * 3u + k] = c[k] / 16.; } }`;

  const WORKER = `const LITE = '${LITE}', GW = ${GW}, GH = ${GH}; let L, gpu, sampler, direct; const nets = {}; self.Module = { locateFile: f => LITE + 'wasm/' + f };
async function load(files) {
  L = await import(LITE + '+esm'); await L.loadLiteRt(LITE + 'wasm/'); gpu = L.getWebGpuDevice(); if (!gpu) throw Error('webgpu'); gpu.lost.then(e => postMessage({ error: 'lost ' + e.message }));
  direct = files.direct && !!gpu.importExternalTexture;   // else (Firefox, Safari) the pictures come as copies
  const module = gpu.createShaderModule({ code: direct ? ${JSON.stringify(SHRINK)} : ${JSON.stringify(SHRINK.replace('texture_external', 'texture_2d<f32>'))} }), use = GPUBufferUsage; sampler = gpu.createSampler({ minFilter: 'linear', magFilter: 'linear' });
  const net = async (name, bytes, entryPoint, dims, wide, tall, constants = {}) => nets[name] = { dims, groups: [wide / 8, tall / 8], model: await L.loadAndCompile(bytes, { accelerator: 'webgpu' }), pipe: gpu.createComputePipeline({ layout: 'auto', compute: { module, entryPoint, constants } }),
    input: gpu.createBuffer({ size: 12 * wide * tall, usage: use.STORAGE | use.COPY_SRC | use.COPY_DST }), box: gpu.createBuffer({ size: 32, usage: use.UNIFORM | use.COPY_DST }) };
  if (files.points) await net('points', new Uint8Array(files.points), 'points', [1, 3, 256, 192], 192, 256);
  if (files.small) await net('small', new Uint8Array(files.small), 'points', [1, 3, 256, 192], 192, 256);
  if (files.nearness) await net('nearness', new Uint8Array(files.nearness), 'nearness', [1, 256, 256, 3], 256, 256);
  if (files.hand) { await net('palm', new Uint8Array(files.hand, 52, 2339878), 'cut', [1, 192, 192, 3], 192, 192, { wide: 192 }); await net('hand', new Uint8Array(files.hand, 2339992, 5478949), 'cut', [1, 224, 224, 3], 224, 224, { wide: 224 }); }
}
let sheet = null, onSheet = null; const wideOf = f => f.displayWidth ?? f.width, tallOf = f => f.displayHeight ?? f.height;
function copied(frame) {   // the picture as a texture, copied once however often it is asked about
  const w = wideOf(frame), h = tallOf(frame); if (sheet?.width !== w || sheet.height !== h) { sheet?.destroy(); onSheet = null; sheet = gpu.createTexture({ size: [w, h], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT }); }
  if (onSheet !== frame) { gpu.queue.copyExternalImageToTexture({ source: frame }, { texture: sheet }, [w, h]); onSheet = frame; } return sheet.createView();
}
// Shrinks the picture for some models in one go and starts them. Their answers come later, all together.
async function ask(frame, ...jobs) {
  const img = direct ? gpu.importExternalTexture({ source: frame }) : copied(frame), work = gpu.createCommandEncoder(), outs = [];
  for (const [n, ...box] of jobs) { gpu.queue.writeBuffer(n.box, 0, new Float32Array(box)); const pass = work.beginComputePass(); pass.setPipeline(n.pipe);
    pass.setBindGroup(0, gpu.createBindGroup({ layout: n.pipe.getBindGroupLayout(0), entries: [img, sampler, { buffer: n.input }, { buffer: n.box }].map((resource, binding) => ({ binding, resource })) })); pass.dispatchWorkgroups(...n.groups); pass.end(); }
  gpu.queue.submit([work.finish()]);
  for (const [n] of jobs) { const t = new L.Tensor(n.input, n.dims, 'float32'); outs.push(await n.model.run([t])); t.delete(); }
  return outs;
}
const read = async outs => { const poke = direct ? 0 : setInterval(() => gpu.queue.submit([]), 1); let v; try { v = await Promise.all(outs.map(o => Promise.all(o.map(t => t.data())))); } finally { clearInterval(poke); }   // Firefox looks for finished work only every 100 ms unless new work comes
  outs.flat().forEach(t => t.delete()); return v; };

/* The body: 133 points and the map of nearness. */
const fit = tall => { const k = Math.min(192, 256 / tall); return [k, 96 - k / 2, 128 - k * tall / 2, k, k * tall]; };
function places([a, b], k) {   // the answers of a model as x, y, score of each of its points
  const [x, y] = a.length < b.length ? [a, b] : [b, a], P = new Float32Array(399);
  const peak = (v, i, n) => { let q = i * n; for (let j = q, e = q + n; j < e; j++) if (v[j] > v[q]) q = j; const j = q - i * n, l = v[q - 1], r = v[q + 1], bend = l - 2 * v[q] + r; return [(j + (j && j < n - 1 && bend < 0 ? (l - r) / bend / 2 : 0)) / 2, v[q]]; };
  for (let i = 0; i < x.length / 384; i++) { const [px, sx] = peak(x, i, 384), [py, sy] = peak(y, i, 512); P.set([(px - 96) / k, (128 - py) / k, Math.min(sx, sy)], i * 3); }
  return P;
}
async function body(frame, tall) {
  const [k, ...box] = fit(tall), [ends, [map]] = await read(await ask(frame, [nets.points, ...box], [nets.nearness, 0, 0, 256, 256])), P = places(ends, k), D = new Float32Array(GW * GH), rows = new Float32Array(GH);
  for (let j = 0; j < 256; j++) { const row = j * GH >> 8; rows[row]++; for (let i = 0; i < 256; i++) D[row * GW + (i * GW >> 8)] += map[j * 256 + i]; } for (let i = 0; i < D.length; i++) D[i] /= rows[i / GW | 0] * 256 / GW;
  return { P, D };
}

/* Hands. A square is { x, y, size, turn } in picture widths from the top left corner, y down; turn 0: the fingers point up. */
const square = (from, to, points, grow, up) => {   // turned so that from -> to points up, around the points, a little further toward the fingers
  const turn = Math.atan2(to[0] - from[0], from[1] - to[1]), c = Math.cos(turn), s = Math.sin(turn), a = points.map(p => p[0] * c + p[1] * s), b = points.map(p => p[1] * c - p[0] * s), lo = [Math.min(...a), Math.min(...b)], hi = [Math.max(...a), Math.max(...b)];
  const u = (lo[0] + hi[0]) / 2, v = (lo[1] + hi[1]) / 2 - up * (hi[1] - lo[1]); return { x: u * c - v * s, y: u * s + v * c, size: Math.max(hi[0] - lo[0], hi[1] - lo[1]) * grow, turn };
};
const around = p => square(p(0), [0, 1].map(k => (p(5)[k] + p(13)[k]) / 4 + p(9)[k] / 2), [0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18].map(p), 2, .1);   // p: point number -> place
const corner = ({ x, y, size, turn }, tall) => { const c = Math.cos(turn) * size, s = Math.sin(turn) * size; return [x, y / tall, c, s / tall, -s, c / tall, 0, 0]; };
const ANCHORS = [[24, 2], [12, 6]].flatMap(([n, each]) => Array.from({ length: n * n * each }, (_, i) => [((i / each | 0) % n + .5) / n, ((i / each / n | 0) + .5) / n]));
async function palms(frame, tall) {   // every palm in the picture, surest first
  const side = Math.max(1, tall), [[a, b]] = await read(await ask(frame, [nets.palm, ...corner({ x: .5, y: tall / 2, size: side, turn: 0 }, tall)])), [box, score] = a.length > b.length ? [a, b] : [b, a], found = [];
  for (let i = 0; i < ANCHORS.length; i++) if (score[i] > 0) { const p = k => [0, 1].map(d => (box[i * 18 + k * 2 + d] / 192 + ANCHORS[i][d] - .5) * side + (d ? tall / 2 : .5)), [x, y] = p(0), w = box[i * 18 + 2] / 192 * side / 2, h = box[i * 18 + 3] / 192 * side / 2; found.push({ score: score[i], x, y, square: () => { const s = square(p(2), p(4), [[x - w, y - h], [x + w, y + h]], 1, 0), up = h; return { ...s, x: x + Math.sin(s.turn) * up, y: y - Math.cos(s.turn) * up, size: Math.max(w, h) * 5.2 }; } }); }
  return found.sort((a, b) => b.score - a.score);
}
// 89.6 = 224 * .4, the depth scale the model was trained with. 21 points in each square: where they are in the picture (widths from its centre, x right, y up, z toward the viewer) and their shape in metres (same axes).
async function fingers(frame, tall, squares) {
  const outs = []; for (const s of squares) if (s) outs.push(...await ask(frame, [nets.hand, ...corner(s, tall)]));
  const got = await read(outs); return squares.map(s => { if (!s) return null; const [at, [sure], [right], shape] = got.shift(), c = Math.cos(s.turn), n = Math.sin(s.turn), lm = new Float32Array(63), world = new Float32Array(63); if (!(sure > .5)) return null;
    for (let i = 0; i < 63; i += 3) { const u = (at[i] / 224 - .5) * s.size, v = (at[i+1] / 224 - .5) * s.size; lm.set([s.x + u * c - v * n - .5, tall / 2 - s.y - u * n - v * c, -at[i+2] / 89.6 * s.size], i); world.set([shape[i] * c - shape[i+1] * n, -shape[i] * n - shape[i+1] * c, -shape[i+2]], i); }
    return { lm, world, right, sure }; });
}
const place = (h, tall) => i => [h.lm[i*3] + .5, tall / 2 - h.lm[i*3+1]];

// One hand alone: found by its palm, then followed from look to look. It stays with the same hand while another one passes.
let mine = null;
async function oneHand(frame, tall, at) {
  const known = mine && at - mine.at < 400 ? mine : null, far = (a, b) => Math.hypot(a.x - b.x, a.y - b.y); let box = known && { ...known.square, x: known.square.x + known.way[0], y: known.square.y + known.way[1] }, h = box && (await fingers(frame, tall, [box]))[0];
  const other = h && known && far(around(place(h, tall)), box) > .25 * box.size && h.right > .5 !== known.right > .5;   // a hand elsewhere, and of the other side: not ours
  if (!h || other) { const near = (await palms(frame, tall)).filter(p => !known || at - known.at > 250 || far(p, known.square) < known.square.size)[0]; box = near?.square(); h = box && (await fingers(frame, tall, [box]))[0]; }
  if (h) { const next = around(place(h, tall)), way = known ? [next.x - known.square.x, next.y - known.square.y].map(v => Math.max(-.3 * next.size, Math.min(.3 * next.size, v))) : [0, 0]; mine = { at, square: next, way, right: known ? known.right * .8 + h.right * .2 : h.right }; }
  return [h];
}

// The rough points of the body only say where a hand is; once its fingers are read, the square follows those and stops shaking.
let turn = 0; const kept = [null, null];
async function look(frame, at, late) {   // late: the card is behind the camera, so only one hand gets its fingers read this time
  const tall = tallOf(frame) / wideOf(frame);
  if (nets.small) return light(frame, at, late, tall);
  if (!nets.points) { const hands = await oneHand(frame, tall, at); return at && postMessage({ hands, tall, at }); }
  const { P, D } = await body(frame, tall), squares = nets.hand && [91, 112].map(o => { let sure = 0; for (let k = o; k < o + 21; k++) sure += P[k*3+2] / 21; return sure > .25 || !at ? around(i => [P[(o + i) * 3] + .5, tall / 2 - P[(o + i) * 3 + 1]]) : null; });
  if (at) postMessage({ P, D, tall, at }, [P.buffer, D.buffer]);
  if (!squares) return; squares.forEach((s, i) => { const k = kept[i]; if (s && k && at - k.at < 120 && Math.hypot(s.x - k.x, s.y - k.y) < .3 * s.size && Math.abs(Math.log(s.size / k.size)) < .45) squares[i] = k; });
  if (late) squares[turn ^= 1] = null; const hands = await fingers(frame, tall, squares); hands.forEach((h, i) => { if (squares[i]) kept[i] = h && h.sure > .8 && h.right > .5 === !!i ? { ...around(place(h, tall)), at } : null; }); if (at) postMessage({ hands, tall, at });
}
/* Phones: the small model gives face, shoulders, elbows and wrists. The fingers come from the hand model, and how near a fist is from how large it looks. The answer has the same shape as body(). */
const palmOf = v => { const q = [0, 5, 9, 13, 17].map(k => [v[k*3], v[k*3+1]]), c = [0, 1].map(d => q.reduce((s, a) => s + a[d], 0) / 5); return Math.sqrt(q.reduce((s, a) => s + (a[0] - c[0]) ** 2 + (a[1] - c[1]) ** 2, 0) / 5); };
const last = [null, null];   // the fingers of each hand as last read, measured from the wrist
async function light(frame, at, late, tall) {
  const [k, ...box] = fit(tall), [ends] = await read(await ask(frame, [nets.small, ...box])), P = places(ends, k), p = i => [P[i*3], P[i*3+1]], eyes = [0, 1].map(d => (p(1)[d] + p(2)[d]) / 2), mouth = eyes.map((v, d) => v + (p(0)[d] - v) * 1.6);
  for (const i of [71, 77]) P.set([...mouth, P[2]], i * 3); const m = Math.max(Math.hypot(P[3] - P[6], P[4] - P[7]) / .063, Math.hypot(eyes[0] - mouth[0], eyes[1] - mouth[1]) / .067, .1);   // m: picture widths per metre at the face
  const guess = [0, 1].map(i => { const W = p(9 + i), E = p(7 + i), l = Math.hypot(W[0] - E[0], W[1] - E[1]) || 1, u = Math.min(.3, .09 * m / l); return [W[0] + (W[0] - E[0]) * u, W[1] + (W[1] - E[1]) * u]; });   // where the hand of that arm must be
  const squares = guess.map((g, i) => { const f = kept[i]; if (f && at - f.at < 250 && Math.hypot(f.x - .5 - g[0], tall / 2 - f.y - g[1]) < .8 * f.size) return f; const W = p(9 + i); return P[(9 + i) * 3 + 2] > .25 || !at ? { x: g[0] + .5, y: tall / 2 - g[1], size: .34 * m, turn: Math.atan2(g[0] - W[0], g[1] - W[1]) } : null; });
  if (late) squares[turn ^= 1] = null; const hands = await fingers(frame, tall, squares), D = new Float32Array(GW * GH), fill = (x, y, r, v) => { for (let j = Math.max(0, (.5 - (y + r) / tall) * GH | 0); j <= Math.min(GH - 1, (.5 - (y - r) / tall) * GH | 0); j++) for (let c = Math.max(0, (x - r + .5) * GW | 0); c <= Math.min(GW - 1, (x + r + .5) * GW | 0); c++) D[j * GW + c] = v; };
  fill(...eyes, .1 * m, 1); fill(...[0, 1].map(d => (P[15 + d] + P[18 + d]) / 2), .16 * m, 1);
  [0, 1].forEach(i => { const h = hands[i], W = p(9 + i); if (squares[i]) kept[i] = h && h.right > .5 === !!i ? { ...around(place(h, tall)), at } : null;
    if (h && h.right > .5 === !!i) last[i] = { at, off: h.lm.map((v, q) => q % 3 < 2 ? v - W[q % 3] : v), sure: h.sure, near: palmOf(h.lm) / Math.max(palmOf(h.world), .01) / m }; else if (last[i] && at - last[i].at > 300) last[i] = null;
    const l = last[i], own = Math.min(1, P[(9 + i) * 3 + 2]); for (let q = 0; q < 21; q++) P.set(l ? [l.off[q*3] + W[0], l.off[q*3+1] + W[1], SURE * l.sure] : [guess[i][0] + ((q % 5) - 2) * .015 * m, guess[i][1] + ((q >> 2) - 2) * .015 * m, .5 * own], (91 + 21 * i + q) * 3);
    let x = 0, y = 0; for (let q = 0; q < 21; q++) { x += P[(91 + 21 * i + q) * 3] / 21; y += P[(91 + 21 * i + q) * 3 + 1] / 21; } fill(x, y, .05, 1 + Math.max(-.5, ((l?.near ?? 1) - 1) * DEEP)); });
  if (!at) return; postMessage({ P, D, tall, at }, [P.buffer, D.buffer]); postMessage({ hands, tall, at });
}
const SURE = .8, DEEP = .15;   // how sure the big model is of a hand it sees, and how strongly its map shows a near one

onmessage = async ({ data }) => {
  try {
    if (data.files) { await load(data.files); const c = new OffscreenCanvas(64, 48); c.getContext('2d'); const f = direct ? new VideoFrame(c, { timestamp: 0 }) : await createImageBitmap(c); await look(f, 0); if (!nets.points) await fingers(f, .75, [{ x: .5, y: .4, size: .5, turn: 0 }]); f.close(); return postMessage({ ready: true }); }   // the first run builds the programs; get it over with
    if (data.frame) { try { await look(data.frame, data.at, data.late); } finally { data.frame.close(); postMessage({ free: true }); } return; }
    for (const from = data.frames.getReader();;) { const t = performance.now(), { value, done } = await from.read(); if (done) return; const now = performance.now(); try { await look(value, performance.timeOrigin + now, now - t < 2); } finally { value.close(); } }
  } catch (e) { postMessage({ error: String(e) }); }
};`;

  // The models are big, so they are kept by the browser after the first visit.
  async function fetchModels(names, progress) {
    const shelf = await globalThis.caches?.open('vurdukca-acar').catch(() => null), all = names.reduce((sum, n) => sum + FILES[n][1], 0); let got = 0;
    return Object.fromEntries(await Promise.all(names.map(async name => {
      const [url] = FILES[name], kept = await shelf?.match(url), r = kept || await fetch(url), parts = []; if (!r.ok) throw Error('model ' + r.status); if (!kept) shelf?.put(url, r.clone()).catch(() => {});
      for (const from = r.body.getReader();;) { const { value, done } = await from.read(); if (done) return [name, await new Blob(parts).arrayBuffer()]; parts.push(value); got += value.length; progress(Math.min(.99, got / all)); }
    })));
  }
  // names: the models to use. onLook(answer, at) gets every look, onLost() is called if the card gives up later. Gives back watch(camera track).
  async function load(names, progress, onLook, onLost) {
    if (!navigator.gpu || !await navigator.gpu.requestAdapter()) throw Error('webgpu');
    if (LIGHT && names.includes('points')) names = ['small', 'hand'];
    const files = await fetchModels(names, progress); progress(1); const worker = new Worker(URL.createObjectURL(new Blob([WORKER], { type: 'text/javascript' }))); let ready = false;
    const direct = !!globalThis.MediaStreamTrackProcessor; let film = null, busy = false, late = false;
    // Without a stream of frames (Firefox, Safari): copies from a hidden film, the newest one whenever the worker is free.
    const send = async () => { if (busy) return late = true; if (!film) return; const was = late; busy = true; late = false; try { const at = performance.timeOrigin + performance.now(), frame = await createImageBitmap(film); worker.postMessage({ frame, at, late: was }, [frame]); } catch { busy = false; } };
    const watch = track => { if (!direct) { const mine = film = Object.assign(document.createElement('video'), { muted: true, playsInline: true, srcObject: new MediaStream([track]) }); const next = () => { if (mine !== film || track.readyState === 'ended') { mine.srcObject = null; if (mine === film) film = null; return; } if (mine.readyState > 1) send(); wait(); }, wait = () => mine.requestVideoFrameCallback ? mine.requestVideoFrameCallback(next) : setTimeout(next, 33); wait(); return mine.play().catch(e => console.error(e)); }
      const { readable } = new MediaStreamTrackProcessor({ track, maxBufferSize: 1 }); worker.postMessage({ frames: readable }, [readable]); };
    return new Promise((done, stop) => {
      worker.onerror = e => stop(Error('tracker ' + e.message));
      worker.onmessage = ({ data }) => {
        if (data.ready) { ready = true; return done(watch); }
        if (data.free) { busy = false; if (late) send(); return; }
        if (data.error) { console.error(data.error); worker.terminate(); return ready ? onLost() : stop(Error(data.error)); }
        onLook(data, data.at - performance.timeOrigin);
      };
      worker.postMessage({ files: { ...files, direct } }, Object.values(files));
    });
  }

  /* What is drawn between two looks. A look comes 30 times a second, the screen draws up to 300 times. Every list holds points: x, y, z, x, y, z...
     The numbers were chosen on a recording of real punches: a quarter of the shake there was before, and no more delay. */
  const { min, max, exp, hypot } = Math, clamp = (v, a, b) => min(b, max(a, v)), ease = (a, b, v) => { v = clamp((v - a) / (b - a), 0, 1); return v * v * (3 - 2 * v); };
  // Alpha-beta filter: calm when you hold still, tight when you move, and it knows the speed. size: the size of the thing seen, in the unit of the points.
  function follow(t, m, at, size) {
    if (!t || at - t.at > 400) return { s: m.slice(), u: m.map(() => 0), at, size };
    const dt = clamp((at - t.at) / 1000, .004, .12), r = m.map((v, k) => v - t.s[k] - t.u[k] * dt), gaps = []; for (let o = 0; o < m.length; o += 3) gaps.push(hypot(r[o], r[o+1], r[o+2] * .4) / size);
    if (gaps.reduce((a, b) => a + b) / gaps.length > 100 * dt) return follow(null, m, at, size);   // no hand is that fast: it was lost and found again
    const a = gaps.map(g => clamp(.3 + g * 8, .3, .9)), part = k => a[k / 3 | 0] * (k % 3 === 2 ? .6 : 1);   // depth is the least certain
    return { s: m.map((_, k) => t.s[k] + t.u[k] * dt + part(k) * r[k]), u: m.map((_, k) => t.u[k] + 1.5 * part(k) ** 2 / (2 - part(k)) * r[k] / dt), at, size };
  }
  // Where it is by now and how fast it goes: the last look carried on, trusted less the older it gets. 8 ms more, because the picture still has to reach the screen.
  function ahead(t, now) {
    const l = max(0, (now + 8 - t.at) / 1000), old = exp(-max(0, l - .06) / .055), lead = min(l, .06) + .055 * (1 - old), sure = t.s.map((_, k) => { const o = k - k % 3; return ease(.2, 1.2, hypot(t.u[o], t.u[o+1], t.u[o+2] * .4) / t.size); });
    return [t.s.map((s, k) => s + t.u[k] * lead * sure[k]), t.u.map((u, k) => u * old * sure[k])];
  }
  // The drawn place x and its speed v glide toward that. A new look bends their way but never makes them jump. rate: how fast an error is worked off.
  function glide(x, v, to, speed, dt, rate = 65) {
    const fade = exp(-rate * dt); for (let k = 0; k < x.length; k++) { const e = x[k] - to[k] + speed[k] * dt, d = v[k] - speed[k], c = d + rate * e; x[k] = to[k] + (e + c * dt) * fade; v[k] = speed[k] + (d - rate * c * dt) * fade; }
  }
  return { load, LIGHT, GW, GH, follow, ahead, glide };
})();
