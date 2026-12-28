// ATELIER browser engine — pure-JS inference for the 64x64 frozen-canvas studio.
// EyeCanvas (170,212) -> HandAdapter (74,436) -> frozen TAESD decoder (1,222,531)
// and CompletionHand64 (525,568). Weights are float16 (decoded to float32).
// No dependencies. Works in the browser and in Node (for parity tests).

const SQRT2 = Math.SQRT2;
const _f32 = new Float32Array(1);
const _u32 = new Uint32Array(_f32.buffer);

export function f16(h) {
  const s = (h & 0x8000) << 16;
  let e = (h >> 10) & 0x1f;
  let m = h & 0x3ff;
  if (e === 0) {
    if (m === 0) { _u32[0] = s; return _f32[0]; }
    e = 1;
    while ((m & 0x400) === 0) { m <<= 1; e--; }
    m &= 0x3ff;
    _u32[0] = s | ((e + 112) << 23) | (m << 13);
    return _f32[0];
  }
  if (e === 31) { _u32[0] = s | 0x7f800000 | (m << 13); return _f32[0]; }
  _u32[0] = s | ((e + 112) << 23) | (m << 13);
  return _f32[0];
}

// Abramowitz & Stegun 7.1.26 erf (|error| < 1.5e-7)
function erf(x) {
  const sign = x < 0 ? -1 : 1;
  x = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return sign * y;
}
function gelu(x) { return 0.5 * x * (1 + erf(x / SQRT2)); }

const ACT = {
  none: null,
  relu: (v) => (v > 0 ? v : 0),
  gelu,
};

function applyAct(data, actName) {
  if (!actName || actName === 'none') return data;
  if (actName === 'relu') { for (let i = 0; i < data.length; i++) if (data[i] < 0) data[i] = 0; }
  else if (actName === 'gelu') { for (let i = 0; i < data.length; i++) data[i] = gelu(data[i]); }
  return data;
}

// generic conv2d, layout NCHW with N=1, PyTorch weight OIHW
export function conv2d(x, inC, H, W, w, b, outC, k, stride, pad, actName) {
  const OH = Math.floor((H + 2 * pad - k) / stride) + 1;
  const OW = Math.floor((W + 2 * pad - k) / stride) + 1;
  const out = new Float32Array(outC * OH * OW);
  const HW = H * W, kk = k * k;
  const act = ACT[actName || 'none'];
  for (let o = 0; o < outC; o++) {
    const ob = o * OH * OW;
    const bias = b ? b[o] : 0;
    const wbase = o * inC * kk;
    for (let oy = 0; oy < OH; oy++) {
      const iy0 = oy * stride - pad;
      for (let ox = 0; ox < OW; ox++) {
        const ix0 = ox * stride - pad;
        let s = bias;
        for (let c = 0; c < inC; c++) {
          const xb = c * HW;
          const wc = wbase + c * kk;
          for (let ky = 0; ky < k; ky++) {
            const iy = iy0 + ky;
            if (iy < 0 || iy >= H) continue;
            const row = xb + iy * W;
            const wk = wc + ky * k;
            for (let kx = 0; kx < k; kx++) {
              const ix = ix0 + kx;
              if (ix < 0 || ix >= W) continue;
              s += x[row + ix] * w[wk + kx];
            }
          }
        }
        out[ob + oy * OW + ox] = act ? act(s) : s;
      }
    }
  }
  return { data: out, C: outC, H: OH, W: OW };
}

// fast k=3, stride=1, pad=1 conv (same arithmetic as conv2d; weight-outer accumulation)
export function conv3(x, C, H, W, w, b, outC, actName) {
  const HW = H * W;
  const out = new Float32Array(outC * HW);
  for (let o = 0; o < outC; o++) {
    const ob = o * HW;
    out.fill(b ? b[o] : 0, ob, ob + HW);
    const w0 = o * C * 9;
    for (let c = 0; c < C; c++) {
      const xb = c * HW;
      const wc = w0 + c * 9;
      for (let ky = 0; ky < 3; ky++) {
        const dy = ky - 1;
        const y0 = dy < 0 ? 1 : 0;
        const y1 = dy > 0 ? H - 1 : H;
        for (let kx = 0; kx < 3; kx++) {
          const wt = w[wc + ky * 3 + kx];
          if (wt === 0) continue;
          const dx = kx - 1;
          const x0 = dx < 0 ? 1 : 0;
          const x1 = dx > 0 ? W - 1 : W;
          for (let y = y0; y < y1; y++) {
            const row = xb + (y + dy) * W;
            const orow = ob + y * W;
            for (let xx = x0; xx < x1; xx++) out[orow + xx] += x[row + xx + dx] * wt;
          }
        }
      }
    }
  }
  return applyAct(out, actName);
}

export function linear(x, inN, outN, w, b, actName) {
  const out = new Float32Array(outN);
  const act = ACT[actName || 'none'];
  for (let o = 0; o < outN; o++) {
    const wb = o * inN;
    let s = b ? b[o] : 0;
    for (let i = 0; i < inN; i++) s += w[wb + i] * x[i];
    out[o] = act ? act(s) : s;
  }
  return out;
}

export function studioFromArrays(manifest, buffer) {
  const raw = new Uint8Array(buffer);
  const t = {};
  for (const [name, info] of Object.entries(manifest.tensors)) {
    const off = info.offset, n = info.shape.reduce((a, b) => a * b, 1);
    if (info.dtype === 'float32') {
      const src = new Uint8Array(buffer, off, n * 4);
      const cpy = new Uint8Array(n * 4);
      cpy.set(src);
      t[name] = new Float32Array(cpy.buffer);
    } else {
      const src = new Uint16Array(buffer, off, n);
      const dst = new Float32Array(n);
      for (let i = 0; i < n; i++) dst[i] = f16(src[i]);
      t[name] = dst;
    }
  }
  return { t, meta: manifest };
}

export async function loadStudio(baseUrl) {
  const [manifest, buf] = await Promise.all([
    fetch(baseUrl + '/weights.json').then((r) => { if (!r.ok) throw new Error('weights.json ' + r.status); return r.json(); }),
    fetch(baseUrl + '/weights.bin').then((r) => { if (!r.ok) throw new Error('weights.bin ' + r.status); return r.arrayBuffer(); }),
  ]);
  return studioFromArrays(manifest, buf);
}

// ---- the studio -----------------------------------------------------------
export function eyeForward(t, img) {
  // img: Float32Array(3*64*64) in [0,1] (CHW)
  const x = new Float32Array(img.length);
  for (let i = 0; i < img.length; i++) x[i] = img[i] * 2 - 1;
  let z = conv2d(x, 3, 64, 64, t['eye.net.0.weight'], t['eye.net.0.bias'], 32, 4, 2, 1, 'gelu');
  z = conv2d(z.data, 32, 32, 32, t['eye.net.2.weight'], t['eye.net.2.bias'], 64, 4, 2, 1, 'gelu');
  z = conv2d(z.data, 64, 16, 16, t['eye.net.4.weight'], t['eye.net.4.bias'], 128, 4, 2, 1, 'gelu');
  z = conv2d(z.data, 128, 8, 8, t['eye.net.6.weight'], t['eye.net.6.bias'], 4, 3, 1, 1, 'none');
  return z.data; // 4 x 8 x 8
}

export function handForward(t, z) {
  let h = conv2d(z, 4, 8, 8, t['hand.net.0.weight'], t['hand.net.0.bias'], 64, 1, 1, 0, 'gelu').data;
  h = conv3(h, 64, 8, 8, t['hand.net.2.weight'], t['hand.net.2.bias'], 64, 'gelu');
  h = conv3(h, 64, 8, 8, t['hand.net.4.weight'], t['hand.net.4.bias'], 64, 'gelu');
  h = conv2d(h, 64, 8, 8, t['hand.net.6.weight'], t['hand.net.6.bias'], 4, 1, 1, 0, 'none').data;
  for (let i = 0; i < h.length; i++) h[i] += z[i];
  return h;
}

export function mlpForward(t, zCue) {
  const mu = t['mu'], sd = t['sd'];
  const D = 256;
  const x = new Float32Array(D);
  for (let i = 0; i < D; i++) x[i] = (zCue[i] - mu[i]) / sd[i];
  let h = linear(x, 256, 512, t['mlp.net.0.weight'], t['mlp.net.0.bias'], 'gelu');
  h = linear(h, 512, 512, t['mlp.net.2.weight'], t['mlp.net.2.bias'], 'gelu');
  const out = linear(h, 512, 256, t['mlp.net.4.weight'], t['mlp.net.4.bias'], 'none');
  for (let i = 0; i < D; i++) out[i] = (x[i] + out[i]) * sd[i] + mu[i];
  return out; // 4 x 8 x 8
}

function upsample2(x, C, H, W) {
  const OH = H * 2, OW = W * 2;
  const out = new Float32Array(C * OH * OW);
  for (let c = 0; c < C; c++) {
    const xb = c * H * W, ob = c * OH * OW;
    for (let y = 0; y < H; y++) {
      const orow0 = ob + (2 * y) * OW, orow1 = orow0 + OW;
      const row = xb + y * W;
      for (let xx = 0; xx < W; xx++) {
        const v = x[row + xx];
        out[orow0 + 2 * xx] = v; out[orow0 + 2 * xx + 1] = v;
        out[orow1 + 2 * xx] = v; out[orow1 + 2 * xx + 1] = v;
      }
    }
  }
  return out;
}

function tinyBlock(t, x, C, H, W, idx) {
  const p = `dec.layers.${idx}.conv.`;
  let h = conv3(x, C, H, W, t[p + '0.weight'], t[p + '0.bias'], C, 'relu');
  h = conv3(h, C, H, W, t[p + '2.weight'], t[p + '2.bias'], C, 'relu');
  h = conv3(h, C, H, W, t[p + '4.weight'], t[p + '4.bias'], C, 'none');
  for (let i = 0; i < h.length; i++) {
    const v = h[i] + x[i];
    h[i] = v > 0 ? v : 0;   // fuse = ReLU
  }
  return h;
}

// TAESD decoder: 4x8x8 latent -> 3x64x64 image in [0,1]
export function decodeLatent(t, latent, onProgress) {
  let x = new Float32Array(latent.length);
  for (let i = 0; i < latent.length; i++) x[i] = Math.tanh(latent[i] / 3) * 3;
  x = conv3(x, 4, 8, 8, t['dec.layers.0.weight'], t['dec.layers.0.bias'], 64, 'relu');
  x = tinyBlock(t, x, 64, 8, 8, 2);
  x = tinyBlock(t, x, 64, 8, 8, 3);
  x = tinyBlock(t, x, 64, 8, 8, 4);
  if (onProgress) onProgress('8×8');
  x = upsample2(x, 64, 8, 8);
  x = conv3(x, 64, 16, 16, t['dec.layers.6.weight'], null, 64, 'none');
  x = tinyBlock(t, x, 64, 16, 16, 7);
  x = tinyBlock(t, x, 64, 16, 16, 8);
  x = tinyBlock(t, x, 64, 16, 16, 9);
  if (onProgress) onProgress('16×16');
  x = upsample2(x, 64, 16, 16);
  x = conv3(x, 64, 32, 32, t['dec.layers.11.weight'], null, 64, 'none');
  x = tinyBlock(t, x, 64, 32, 32, 12);
  x = tinyBlock(t, x, 64, 32, 32, 13);
  x = tinyBlock(t, x, 64, 32, 32, 14);
  if (onProgress) onProgress('32×32');
  x = upsample2(x, 64, 32, 32);
  x = conv3(x, 64, 64, 64, t['dec.layers.16.weight'], null, 64, 'none');
  x = tinyBlock(t, x, 64, 64, 64, 17);
  if (onProgress) onProgress('64×64');
  x = conv3(x, 64, 64, 64, t['dec.layers.18.weight'], t['dec.layers.18.bias'], 3, 'none');
  for (let i = 0; i < x.length; i++) {
    const v = x[i];
    x[i] = v < 0 ? 0 : (v > 1 ? 1 : v);
  }
  return x; // 3 x 64 x 64 in [0,1]
}

// one fragment -> latents (EyeCanvas -> HandAdapter; CompletionHand64)
export function pushFragment(t, img) {
  const zCue = handForward(t, eyeForward(t, img));
  const zMlp = mlpForward(t, zCue);
  return { zCue, zMlp };
}


