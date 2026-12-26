# Development Guide

## Project

`goneat` is a Go library for building live simulation / training / execution
environments around NeuroEvolution of Augmenting Topologies (NEAT) and
HyperNEAT. It controls arbitrary software through *adapters* that vectorize
arbitrary inputs into the `[-1, 1]` "NEAT world" and translate neural outputs
back into the controlled program.

## Toolchain

- Go 1.27 (`go 1.27` in `go.mod`).
- Standard library only. No third-party dependencies.
- JSON serialization uses the stable `encoding/json` package.
- SIMD vector operations use the portable `simd` package behind
  `GOEXPERIMENT=simd`; a scalar fallback is used otherwise.

## Commands

Always run these before considering a task done:

```sh
make fmt        # go fmt ./...
make vet        # go vet ./...
make test       # go test ./...
make test-e2e   # go test ./e2e-tests/...
make test-race  # go test -race ./...
make test-simd  # GOEXPERIMENT=simd go test ./...
make bench      # benchmarks across all packages
make bench-simd # benchmarks across all packages (SIMD)
make bench-xor  # training correctness/efficiency (loss + optimizer comparison)
make bench-phases # phase comparison over standard benchmarks (slow)
```

Run `gorify .` for the code-style rules; the paired
`engine/vector/vector_scalar.go` / `engine/vector/vector_simd.go` build-tag
files are the documented exception. `gofmt`, `go vet` and tests are the gate.

## Conventions

- Follow `docs/codestyle.md` for all Go code in this repository.
- Human-readable names for variables, functions, types and packages.
- Categorical packages: `engine/neat`, `engine/backprop`, `engine/hyperneat`,
  `engine/memory`, `engine/vector`, `adapter`, `agent`, `simulation`. Memory
  integrations live in `engine/memory/controller`, `engine/memory/neatbridge`,
  and `engine/memory/cppn`.
- No global `math/rand`: every stochastic component takes a seeded
  `*random.Rand` so runs are reproducible.
- Determinism: `InlineRunner` and `ChannelRunner` must produce identical
  results for the same seed.
- `engine/backprop/Trainer_test.go` and `engine/backprop/xor_bench_test.go`
  are the training proof/regression harness: deterministic XOR training tests
  in `Trainer_test.go` plus benchmarks reporting `iters/op`, `final_loss` and
  `solve_rate`. Run `make bench-xor` before and after training-related changes
  and compare.
- HyperNEAT supports two gradient paths: `agent.NewHyperNeatBrain` trains
  substrate weights; `hyperneat.CPPNTrainer` differentiates substrate loss back
  into the CPPN.
- External memory lives in `engine/memory`; NEAT controller wiring, sequence
  BPTT, hybrid search, CPPN projection, and offline bidirectional helpers live
  in public `engine/memory/controller`, `engine/memory/neatbridge`, and
  `engine/memory/cppn` packages. Keep the core `engine/memory` package independent
  of `engine/neat`. See `docs/memory.md`.
- Memory changes should preserve finite-difference gradient checks for
  projector/layer norm, single/multi-write, sequence BPTT, and temporal-link
  modes, and keep the memory ablation example passing.
- Phased Searching lives in `engine/neat/Phase.go` with options in
  `PhaseOptions.go` and controller state in `phaseController.go`: phases
  Default (complexify), Prune (simplify), Backprop and Hybrid.
  `Options.Phases` selects
  a fixed mode or a cycling schedule; `PhaseTrainer` is injected so
  `engine/neat` never imports `engine/backprop`.
- Standard comparison tasks and the phase benchmark live in `benchmarks/`.
- Some e2e scenarios auto-save runtime state to the working directory as
  `*_snapshot.json` / `*_population.json`; these are git-ignored, including via
  per-scenario `.gitignore` files. Do not commit them. Browser demos under
  `examples/` do not write runtime artifacts into the repository.
- Do not commit generated coverage files or `references/`.

## Layout

```
engine/vector     SIMD/scalar math kernels
engine/neat       genetic core (genome, network, species, population)
engine/backprop   differentiable graph over a neat.Genome
engine/hyperneat  CPPN, substrate layouts, ES-HyperNEAT
engine/memory     ADNC-inspired content-based/multi-write/DNC memory unit
adapter           sensor/control vectorizers and placement manifest
agent             Agent, Brain, Trainer, Training
simulation        World, Simulation, callbacks, runners, snapshot
examples/          point_classifier, memory_inspector, memory_babi (browser demos)
e2e-tests/         xor, pong, hyperneat, hyperneat_gradient, parabola,
                  memory_delayed_recall, memory_context_rule, memory_incident,
                  memory_hybrid, memory_cppn, memory_qa, memory_ablation,
                  point_classifier, memory_inspector, memory_babi
e2e-tests/internal/memorytask  task-specific memory scenario helpers
benchmarks/       parity, multiplexer, cartpole, polynomial, phase comparison
docs/             architecture, implementation, testing, memory, development, codestyle
```
