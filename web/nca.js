// Neural Cellular Automaton in plain JavaScript: the same update rule as regrow/nca.py.
// state layout: channel-major Float32Array of size C * G * G

export class NCA {
  constructor(model) {
    this.G = model.grid;
    this.C = model.channels;
    this.H = model.hidden;
    this.w1 = Float32Array.from(model.w1); // H x 3C
    this.b1 = Float32Array.from(model.b1); // H
    this.w2 = Float32Array.from(model.w2); // C x H
    this.target = Float32Array.from(model.target); // 4 x G x G
    this.state = new Float32Array(this.C * this.G * this.G);
    this.next = new Float32Array(this.C * this.G * this.G);
    this.perc = new Float32Array(3 * this.C);
    this.hid = new Float32Array(this.H);
    this.alive = new Uint8Array(this.G * this.G);
    this.fireRate = 0.5;
    this.targetArea = 0;
    for (let i = 0; i < this.G * this.G; i++) if (this.target[3 * this.G * this.G + i] > 0.1) this.targetArea++;
  }

  seed() {
    this.state.fill(0);
    const G = this.G, c0 = (G >> 1) * G + (G >> 1);
    for (let c = 3; c < this.C; c++) this.state[c * G * G + c0] = 1;
  }

  _aliveMask(s, out) {
    const G = this.G, A = 3 * G * G;
    for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
      let m = 0;
      for (let dy = -1; dy <= 1 && !m; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = y + dy, xx = x + dx;
        if (yy < 0 || yy >= G || xx < 0 || xx >= G) continue;
        if (s[A + yy * G + xx] > 0.1) { m = 1; break; }
      }
      out[y * G + x] = m;
    }
  }

  step() {
    const { G, C, H, w1, b1, w2, perc, hid } = this;
    const N = G * G, s = this.state, n = this.next;
    this._aliveMask(s, this.alive);
    const pre = this.alive.slice();
    n.set(s);
    const at = (c, y, x) => (y < 0 || y >= G || x < 0 || x >= G) ? 0 : s[c * N + y * G + x];
    for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
      const i = y * G + x;
      if (!pre[i]) continue;                 // empty space far from life never changes
      if (Math.random() > this.fireRate) continue;
      for (let c = 0; c < C; c++) {
        const tl = at(c, y - 1, x - 1), t = at(c, y - 1, x), tr = at(c, y - 1, x + 1);
        const l = at(c, y, x - 1), m = at(c, y, x), r = at(c, y, x + 1);
        const bl = at(c, y + 1, x - 1), b = at(c, y + 1, x), br = at(c, y + 1, x + 1);
        perc[3 * c] = m;
        perc[3 * c + 1] = (tr + 2 * r + br - tl - 2 * l - bl) / 8;
        perc[3 * c + 2] = (bl + 2 * b + br - tl - 2 * t - tr) / 8;
      }
      for (let h = 0; h < H; h++) {
        let acc = b1[h];
        const o = h * 3 * C;
        for (let k = 0; k < 3 * C; k++) acc += w1[o + k] * perc[k];
        hid[h] = acc > 0 ? acc : 0;
      }
      for (let c = 0; c < C; c++) {
        let acc = 0;
        const o = c * H;
        for (let h = 0; h < H; h++) acc += w2[o + h] * hid[h];
        n[c * N + i] += acc;
      }
    }
    this._aliveMask(n, this.alive);
    for (let i = 0; i < N; i++) if (!(pre[i] && this.alive[i])) for (let c = 0; c < C; c++) n[c * N + i] = 0;
    this.state = n;
    this.next = s;
  }

  // distance to the target: 1 = perfect gecko, 0 = far away
  health() {
    const N = this.G * this.G;
    let err = 0;
    for (let k = 0; k < 4 * N; k++) { const d = this.state[k] - this.target[k]; err += d * d; }
    err /= 4 * N;
    return Math.max(0, 1 - err / 0.03);
  }

  erase(cx, cy, r) {
    const G = this.G, N = G * G;
    for (let y = 0; y < G; y++) for (let x = 0; x < G; x++)
      if ((x - cx) ** 2 + (y - cy) ** 2 < r * r) for (let c = 0; c < this.C; c++) this.state[c * N + y * G + x] = 0;
  }

  cutHalf(side) {
    const G = this.G, N = G * G, h = G >> 1;
    for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
      const kill = side === 'right' ? x >= h : side === 'left' ? x < h : side === 'top' ? y < h : y >= h;
      if (kill) for (let c = 0; c < this.C; c++) this.state[c * N + y * G + x] = 0;
    }
  }

  scramble(sigma) {
    const G = this.G, N = G * G;
    for (let i = 0; i < N; i++) {
      if (this.state[3 * N + i] <= 0.1) continue;
      for (let c = 4; c < this.C; c++) {
        const u = 1 - Math.random(), v = Math.random();
        this.state[c * N + i] += sigma * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
      }
    }
  }
}
