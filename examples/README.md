# Interactive Examples

This directory contains human-facing WebAssembly/browser demos:

- [`point_classifier`](point_classifier/README.md) — interactive 2D point
  classifier with evolution and backpropagation.
- [`memory_inspector`](memory_inspector/README.md) — learned-memory inspector
  with controller/CPPN graphs and direct memory probing.
- [`memory_babi`](memory_babi/README.md) — interactive mini bAbI story memory
  with typed statements/questions, sentence history, and a persistent memory
  heatmap.

Each demo is self-contained apart from shared Go packages under `engine/` and
its `demo` subpackage. Build and serve from the demo directory:

```sh
make build
make serve
```

Native Go smoke runners and regression tests for these demos live in
`../e2e-tests`.
