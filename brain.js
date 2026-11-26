// Brain = gait genome ("basic knowledge": stepping rhythm + balance reflexes)
//       + a small recurrent neural net that adds learned corrections on top.
export const N_IN = 35, N_H = 12, N_OUT = 17;
const N_W = N_IN * N_H + N_H * N_H + N_H * N_OUT + N_H + N_OUT;

// name, default, min, max
export const GENES = [
  ['freq', 1.5, 0.6, 2.6],      // 0 steps rhythm (Hz)
  ['hipAmp', 0.25, 0, 0.9],     // 1 hip swing
  ['kneeAmp', 0.6, 0, 1.8],     // 2 knee lift during swing
  ['kneePh', 0, -1.5, 1.5],     // 3 knee phase
  ['ankAmp', 0.2, 0, 0.6],      // 4 ankle roll-off
  ['ankPh', 0.8, -3, 3],        // 5 ankle phase
  ['rollAmp', 0.07, 0, 0.3],    // 6 weight shift (hip roll)
  ['rollPh', 1.57, -3.1, 3.1],  // 7 weight shift phase
  ['lean', 0.1, -0.2, 0.4],    // 8 forward lean of the torso
  ['balAnk', 1.2, 0, 3],        // 9 ankle balance reflex
  ['balAnkD', 0.25, 0, 1],      // 10 ankle balance damping
  ['balHip', 0.5, 0, 2],        // 11 hip balance reflex
  ['armAmp', 0.3, 0, 0.9],      // 12 arm swing
  ['kneeBase', 0.12, 0, 0.5],   // 13 soft knees
  ['stepThr', 0.12, 0, 0.5],    // 14 balance test: how far off balance before he takes a recovery step
  ['stepRng', 0.25, 0.05, 0.8], // 15 balance test: how far past that until full stepping
];
const N_G = GENES.length;

function gauss() {
  let u = 0, v = 0;
  while (!u) u = Math.random();
  while (!v) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(6.2831853 * v);
}
const clampG = (i, x) => Math.min(GENES[i][3], Math.max(GENES[i][2], x));

export class Brain {
  constructor(w, g) {
    this.w = w ? Float32Array.from(w) : Float32Array.from({ length: N_W }, () => gauss() * 0.15);
    this.g = g ? Float32Array.from(g) : Float32Array.from(GENES, (d, i) => clampG(i, d[1] + gauss() * 0.08 * (d[3] - d[2])));
    this.h = new Float32Array(N_H);
    this.out = new Float32Array(N_OUT);
  }
  reset() { this.h.fill(0); this.out.fill(0); }

  think(inp) {
    const w = this.w, oRec = N_IN * N_H, oOut = oRec + N_H * N_H, oBh = oOut + N_H * N_OUT, oBo = oBh + N_H;
    const nh = new Float32Array(N_H);
    for (let j = 0; j < N_H; j++) {
      let s = w[oBh + j];
      for (let i = 0; i < N_IN; i++) s += inp[i] * w[j * N_IN + i];
      for (let i = 0; i < N_H; i++) s += this.h[i] * w[oRec + j * N_H + i];
      nh[j] = Math.tanh(s);
    }
    this.h = nh;
    for (let o = 0; o < N_OUT; o++) {
      let s = w[oBo + o];
      for (let j = 0; j < N_H; j++) s += nh[j] * w[oOut + o * N_H + j];
      this.out[o] = Math.tanh(s);
    }
    return this.out;
  }

  // child that mostly copies a, with ~25% of its weights/genes taken from b
  static cross(a, b) {
    const c = new Brain(a.w, a.g);
    for (let i = 0; i < N_W; i++) if (Math.random() < 0.25) c.w[i] = b.w[i];
    for (let i = 0; i < N_G; i++) if (Math.random() < 0.25) c.g[i] = b.g[i];
    return c;
  }

  mutate(rate, sigma) {
    const c = new Brain(this.w, this.g);
    for (let i = 0; i < N_W; i++) if (Math.random() < rate) c.w[i] += gauss() * sigma;
    for (let i = 0; i < N_G; i++) if (Math.random() < 0.35) c.g[i] = clampG(i, c.g[i] + gauss() * 0.08 * (GENES[i][3] - GENES[i][2]));
    return c;
  }
}
