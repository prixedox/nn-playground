# Neural Network Playground

Train a tiny neural network on 2-D classification data, **live in your
browser**: <https://prixedox.github.io/nn-playground/>

Everything is hand-written vanilla JavaScript — forward pass,
**backpropagation**, mini-batch **SGD**, rendering. No ML libraries, no build
step, no dependencies (~600 lines total).

## What you can play with

- **Datasets** — two Gaussians, circle, XOR, spiral (+ noise slider)
- **Input features** — x₁, x₂, x₁², x₂², x₁x₂, sin(x₁), sin(x₂)
- **Architecture** — 0–5 hidden layers, 1–8 neurons each, edited live
- **Training** — learning rate, batch size, activation (tanh / ReLU / sigmoid)
- **Visuals** — decision-boundary heatmap, weight diagram (colour = sign,
  thickness = magnitude), train/test loss curves, test accuracy

Try: *spiral* dataset with only x₁/x₂ and one small layer (it struggles),
then add sin features or more neurons and watch it click. Press **Space**
to start/pause training.

## How it works

| File | What's inside |
|------|---------------|
| `nn.js` | `Network` class — Xavier/He init, forward pass, backprop, SGD |
| `data.js` | dataset generators (Box–Muller noise) + feature transforms |
| `app.js` | UI state, training loop (`requestAnimationFrame`), canvas rendering |
| `test.html` | self-test page: numerical gradient check vs. backprop, XOR learnability, dataset sanity |

Labels are ±1, the output neuron is tanh, loss is squared error — the same
setup as TensorFlow Playground, which inspired this project.

## Run locally

No server needed — just open `index.html` in a browser.
To run the tests, open `test.html` (it prints PASS/FAIL lines; the backprop
gradients match numerical gradients to ~1e-11).
