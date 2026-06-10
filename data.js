"use strict";

/*
 * data.js — synthetic 2-D classification datasets and input features.
 * Raw points live in the domain [-6, 6] x [-6, 6]; labels are ±1.
 */

const DOMAIN = 6; // points and the rendered grid span [-DOMAIN, DOMAIN]

function rand(a, b) {
  return a + Math.random() * (b - a);
}

function randNorm(mean, std) {
  // Box–Muller transform
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return mean + std * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/* Each generator returns n points: { p: [x1, x2], y: ±1 }.
 * noise ∈ [0, 0.5] controls how messy the classes get. */
const Datasets = {
  gaussians: {
    label: "Two Gaussians",
    gen(n, noise) {
      const pts = [];
      for (let i = 0; i < n; i++) {
        const y = i % 2 === 0 ? 1 : -1;
        const c = y === 1 ? 2.2 : -2.2;
        const std = 0.9 + noise * 2.5;
        pts.push({ p: [randNorm(c, std), randNorm(c, std)], y });
      }
      return pts;
    },
  },

  circle: {
    label: "Circle",
    gen(n, noise) {
      const pts = [];
      const R = 5;
      for (let i = 0; i < n; i++) {
        const inside = i % 2 === 0;
        const r = inside ? rand(0, R * 0.5) : rand(R * 0.72, R);
        const t = rand(0, 2 * Math.PI);
        const jitter = noise * R * 0.35;
        pts.push({
          p: [r * Math.cos(t) + randNorm(0, jitter || 1e-9),
              r * Math.sin(t) + randNorm(0, jitter || 1e-9)],
          y: inside ? 1 : -1,
        });
      }
      return pts;
    },
  },

  xor: {
    label: "XOR",
    gen(n, noise) {
      const pts = [];
      for (let i = 0; i < n; i++) {
        let x = rand(-5, 5);
        let z = rand(-5, 5);
        x += x >= 0 ? 0.3 : -0.3; // keep a small gap around the axes
        z += z >= 0 ? 0.3 : -0.3;
        const y = x * z >= 0 ? 1 : -1;
        const jitter = noise * 2.5;
        pts.push({
          p: [x + randNorm(0, jitter || 1e-9), z + randNorm(0, jitter || 1e-9)],
          y,
        });
      }
      return pts;
    },
  },

  spiral: {
    label: "Spiral",
    gen(n, noise) {
      const pts = [];
      const half = Math.floor(n / 2);
      for (let s = 0; s < 2; s++) {
        const y = s === 0 ? 1 : -1;
        for (let i = 0; i < half; i++) {
          const frac = i / half;
          const r = frac * 5;
          const t = 1.75 * frac * 2 * Math.PI + s * Math.PI;
          const jitter = 0.1 + noise * 1.5;
          pts.push({
            p: [r * Math.sin(t) + randNorm(0, jitter),
                r * Math.cos(t) + randNorm(0, jitter)],
            y,
          });
        }
      }
      return pts;
    },
  },
};

/* Input features the network can be fed. Non-linear features are scaled
 * back into roughly the same range as the raw coordinates. */
const FEATURES = [
  { key: "x1",    label: "x₁",          f: (p) => p[0] },
  { key: "x2",    label: "x₂",          f: (p) => p[1] },
  { key: "x1sq",  label: "x₁²",    f: (p) => (p[0] * p[0]) / DOMAIN },
  { key: "x2sq",  label: "x₂²",    f: (p) => (p[1] * p[1]) / DOMAIN },
  { key: "x1x2",  label: "x₁x₂",   f: (p) => (p[0] * p[1]) / DOMAIN },
  { key: "sinx1", label: "sin(x₁)",     f: (p) => Math.sin(p[0]) },
  { key: "sinx2", label: "sin(x₂)",     f: (p) => Math.sin(p[1]) },
];

function featurize(p, activeFeatures) {
  const v = new Array(activeFeatures.length);
  for (let i = 0; i < activeFeatures.length; i++) v[i] = activeFeatures[i].f(p);
  return v;
}
