# End-to-End Scenarios

This directory contains Go-side end-to-end training scenarios and their
regression tests. They remain runnable commands where useful, for example:

```sh
go test ./e2e-tests/...
go test ./e2e-tests/memory_cppn -count=1
go run ./e2e-tests/xor
go run ./e2e-tests/memory_ablation
go run ./e2e-tests/point_classifier -generations 30
```

The interactive browser demos live under `../examples`. Scenario-only helpers
that are shared between memory tests live in `internal/memorytask`; reusable
memory controller, BPTT, and CPPN integration lives in public packages under
`engine/memory`.

`point_classifier`, `memory_inspector`, and `memory_babi` here are native
smoke/regression harnesses for the corresponding browser demos. They import
the demo packages from `../examples`, so there is no duplicate training
implementation. `memory_babi` can also regenerate the browser demo's embedded
pretrained checkpoint with `-train -write-checkpoint`.
