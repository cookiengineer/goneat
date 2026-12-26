# GoNEAT Point Classifier Example

An interactive 2D classification demo built with Go's `js/wasm` backend and
`goneat`'s `engine/neat` + `engine/backprop` packages.

![GoNEAT Point Classifier showing a two-circle dataset and its evolved network](screenshot.png)

*The two-circle preset after evolution, with the decision boundary and evolved network.*

## Features

- Click or drag on the field to add points to Class 0 or Class 1.
- Choose a deterministic preset dataset or use custom points.
- Evolve a feed-forward NEAT population while refining weights with backpropagation.
- Inspect the evolved network as an SVG graph with per-node activation
  functions, activation values, and weighted connections.
- Drive training from the browser with single-step or automatic runs.

## Building and Running

Requirements: Go 1.27 only.

```sh
cd examples/point_classifier;

make build;
make serve;
```

Open <http://127.0.0.1:8080>. `make build` compiles `point_classifier.wasm`
and copies the matching `wasm_exec.js` from your Go installation into `public/`.

You can also run the static server directly after building:

```sh
go run ./examples/point_classifier -serve
```

The server binds to `127.0.0.1:8080` by default. Override the address or public
directory with `-addr` and `-public`.

The native smoke harness and Go-side tests live with the other end-to-end
scenarios:

```sh
go run ./e2e-tests/point_classifier -preset xor -generations 30
go test ./e2e-tests/point_classifier
```

## WASM bridge

The WASM module exposes `window.goneatPointClassifier`.

Every function returns a JSON response object `{ "ok": true, "state": ... }`
(or `{ "ok": false, "error": ... }` error object):

- `create(configJson)` creates a session.
- `setConfig(configJson)` updates live parameters.
- `setDataset(kind)` selects `custom`, `circle`, `xor`, `gaussians`, or `spiral`.
- `addPoint(x, y, label)` adds a normalized point.
- `clearPoints()`
- `evolve()` evolves one generation of backprop-assisted evolution.
- `backprop(iterations)` applies extra backprop steps to current genomes.
- `resetPopulation()`
- `predictGrid(width, height)` returns a base64 byte grid of probabilities.
- `getState()`
