"use strict";

/*
 * nn.js — a tiny feed-forward neural network with backpropagation.
 * No dependencies; everything (forward pass, gradients, SGD) is from scratch.
 *
 * Conventions:
 *   - Binary classification with labels y ∈ {-1, +1}.
 *   - Output layer is always tanh (so predictions live in [-1, 1]).
 *   - Loss is squared error: 0.5 * (pred - y)^2.
 *   - Activation derivatives are expressed in terms of the *output* value,
 *     which is all backprop needs and avoids caching pre-activations.
 */

const Activations = {
  tanh:    { f: (x) => Math.tanh(x),           df: (y) => 1 - y * y },
  relu:    { f: (x) => (x > 0 ? x : 0),        df: (y) => (y > 0 ? 1 : 0) },
  sigmoid: { f: (x) => 1 / (1 + Math.exp(-x)), df: (y) => y * (1 - y) },
};

class Network {
  /**
   * @param {number[]} sizes  layer widths, e.g. [2, 4, 2, 1]
   * @param {string} hiddenAct  key into Activations for hidden layers
   */
  constructor(sizes, hiddenAct) {
    this.sizes = sizes.slice();
    this.hiddenAct = hiddenAct;
    // weights[l][j][i] connects neuron i of layer l to neuron j of layer l+1
    this.weights = [];
    this.biases = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const fanIn = sizes[l];
      const fanOut = sizes[l + 1];
      // He init for ReLU, Xavier/Glorot otherwise
      const scale = hiddenAct === "relu"
        ? Math.sqrt(2 / fanIn)
        : Math.sqrt(6 / (fanIn + fanOut));
      const W = [];
      const b = [];
      for (let j = 0; j < fanOut; j++) {
        const row = new Array(fanIn);
        for (let i = 0; i < fanIn; i++) row[i] = (Math.random() * 2 - 1) * scale;
        W.push(row);
        b.push(0);
      }
      this.weights.push(W);
      this.biases.push(b);
    }
  }

  /** Forward pass; returns activations per layer (index 0 = input). */
  forward(x) {
    const as = [x];
    for (let l = 0; l < this.weights.length; l++) {
      const act = l === this.weights.length - 1
        ? Activations.tanh
        : Activations[this.hiddenAct];
      const prev = as[l];
      const out = new Array(this.sizes[l + 1]);
      for (let j = 0; j < out.length; j++) {
        let z = this.biases[l][j];
        const wj = this.weights[l][j];
        for (let i = 0; i < prev.length; i++) z += wj[i] * prev[i];
        out[j] = act.f(z);
      }
      as.push(out);
    }
    return as;
  }

  /** Scalar prediction in [-1, 1]. */
  predict(x) {
    const as = this.forward(x);
    return as[as.length - 1][0];
  }

  /**
   * One SGD step on a mini-batch of {x, y} examples.
   * Returns the mean loss over the batch (computed before the update).
   */
  trainBatch(batch, lr) {
    const L = this.weights.length;
    const gW = this.weights.map((W) => W.map((row) => row.map(() => 0)));
    const gB = this.biases.map((b) => b.map(() => 0));
    let lossSum = 0;

    for (const ex of batch) {
      const as = this.forward(ex.x);
      const out = as[L][0];
      const err = out - ex.y;
      lossSum += 0.5 * err * err;

      // delta = dLoss/dz, starting at the (tanh) output layer
      let delta = [err * Activations.tanh.df(out)];
      for (let l = L - 1; l >= 0; l--) {
        const prev = as[l];
        for (let j = 0; j < delta.length; j++) {
          gB[l][j] += delta[j];
          const g = gW[l][j];
          for (let i = 0; i < prev.length; i++) g[i] += delta[j] * prev[i];
        }
        if (l > 0) {
          const act = Activations[this.hiddenAct];
          const next = new Array(prev.length);
          for (let i = 0; i < prev.length; i++) {
            let s = 0;
            for (let j = 0; j < delta.length; j++) s += this.weights[l][j][i] * delta[j];
            next[i] = s * act.df(prev[i]);
          }
          delta = next;
        }
      }
    }

    const k = lr / batch.length;
    for (let l = 0; l < L; l++) {
      for (let j = 0; j < this.weights[l].length; j++) {
        this.biases[l][j] -= k * gB[l][j];
        const W = this.weights[l][j];
        const g = gW[l][j];
        for (let i = 0; i < W.length; i++) W[i] -= k * g[i];
      }
    }
    return lossSum / batch.length;
  }

  meanLoss(set) {
    if (!set.length) return 0;
    let s = 0;
    for (const ex of set) {
      const e = this.predict(ex.x) - ex.y;
      s += 0.5 * e * e;
    }
    return s / set.length;
  }

  accuracy(set) {
    if (!set.length) return 0;
    let c = 0;
    for (const ex of set) {
      if ((this.predict(ex.x) >= 0 ? 1 : -1) === ex.y) c++;
    }
    return c / set.length;
  }
}
