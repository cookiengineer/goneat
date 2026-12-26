# GoNEAT Memory Inspector Example

An interactive WebAssembly demo for understanding what a CPPN-projected NEAT
controller writes into an ADNC-style content-addressed memory unit. It follows
the structure of the Point Classifier demo and uses `engine/memory`,
`engine/hyperneat`, `engine/backprop`, `engine/neat`, and the public
`engine/memory/controller`, `engine/memory/neatbridge`, and
`engine/memory/cppn` packages.

![GoNEAT Memory Inspector showing the evolved controller and CPPN projector graphs](screenshot-01.png)

*The evolved controller and CPPN projector graphs, with a learned replay tick selected.*

![GoNEAT Memory Inspector showing the memory heatmap and direct read/write query panel](screenshot-02.png)

*The learned memory heatmap, allocation state, and direct read/write query panel.*

## Features

- Train a fixed-topology NEAT controller and CPPN-generated memory signal
  projector with sequence BPTT on an associative key/value recall task.
- Inspect the controller graph tick by tick and switch to the CPPN graph and
  its generated projector weights.
- View the memory matrix as a diverging-value heatmap together with usage,
  write weighting, and read weighting.
- Query and write a clone of the learned final memory state directly through
  `memory.Unit.Step`:
  - Read forces the write gate closed, shows the readout and read-weighted
    slots, and proves that memory cell values stay unchanged.
  - Write selects slots through least-used allocation or content matching,
    highlights every changed cell with before/after values, and shows the
    effective gates and weighted slots.
- Load learned write keys, learned query keys, and current slot rows as form
  presets.
- Restore the inspector clone to the exact learned baseline without changing
  the trained controller or CPPN.

The learned parameters are the controller and CPPN weights. The memory matrix
is episode working state. Each day or incident should start from a fresh state;
the demo deliberately keeps the learned baseline separate from the temporary
inspector clone.

## Building and Running

Requirements: Go 1.27 or newer.

```sh
cd examples/memory_inspector;
make build;
make serve;
```

Open <http://127.0.0.1:8080>. `make build` compiles
`memory_inspector.wasm` and copies the matching `wasm_exec.js` from your Go
installation into `public/`.

You can also run the static server directly after building:

```sh
go run ./examples/memory_inspector -serve
```

The server binds to `127.0.0.1:8080` by default. Override the address or public
directory with `-addr` and `-public`.

The native training smoke harness and Go-side tests live with the other
end-to-end scenarios:

```sh
go run ./e2e-tests/memory_inspector -epochs 80
go test ./e2e-tests/memory_inspector
```

## WASM bridge

The WASM module exposes `window.goneatMemoryInspector`. Every function returns
a JSON response object `{ "ok": true, "state": ... }` or
`{ "ok": false, "error": ... }`:

- `create(configJson)` creates a session (`seed`, `epochs`, `trace_episode`).
- `train(epochs)` runs sequence BPTT epochs and refreshes the learned baseline.
- `resetTraining()` resets the model, optimizer state, and baseline.
- `read(requestJson)` reads with `{ "key": [...], "strength": number }` on the
  inspector clone.
- `write(requestJson)` writes with
  `{ "key": [...], "value": [...], "strength": number, "addressing": "allocate"|"content", "overwrite": bool }`.
- `resetInspector()` restores the inspector clone to the learned baseline.
- `getState()` returns the current session state.

## Inspecting memory semantics

`Read` and `Write` use the public `memory.Unit.Step` equations with
teacher-forced raw signals. In particular:

- A direct Read closes the write gate, so memory cells do not change. Usage
  retention and read weighting can still update because they are part of the
  unit step.
- A direct Write is content-addressed. It cannot target an arbitrary slot
  index directly. The addressing mode and key determine slot selection through
  allocation and cosine attention, and the UI highlights the slots and cells
  the unit actually chose.
- Strength values are raw signal inputs. Effective gate and strength values
  after sigmoid/oneplus transforms are shown in the result panel.
