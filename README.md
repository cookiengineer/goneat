# GoNEAT Decision Engine

This projects evolved out of the learnings from the previous [lycheejs](https://github.com/cookiengineer/lycheejs)
Engine Project.

It is a HyperNEAT based decision engine, made for embedding into other Go programs
to allow meta-learning, live training and evaluation, and the automated evolution
of adaptive neural network graphs.

Due to HyperNEAT and NEAT only requiring one generic input matrix and a bias node,
this can be freely combined with other sensors that normalized their output into
vector space (from `-1.0` to `+1.0`).

Additionally, this NEAT based decision engine also contains a memory implementation
which is similar to the memory unit concept of DNCs (Differentiable Neural Computers),
which allows through tokenization and normalization adapters to reuse the same vector
based format that the world of NEAT/HyperNEAT uses.

|                                                                                                                     |                                                                                                           |
|:-------------------------------------------------------------------------------------------------------------------:|:---------------------------------------------------------------------------------------------------------:|
| ![GoNEAT Point Classifier](examples/point_classifier/screenshot.png)<br>**Point Classifier**                        | ![GoNEAT Story Memory](examples/memory_babi/screenshot.png)<br>**Story Memory**                           |
| ![GoNEAT Memory Inspector](examples/memory_inspector/screenshot-01.png)<br>**CPPN Memory Controller and Projector** | ![GoNEAT Memory Inspector](examples/memory_inspector/screenshot-02.png)<br>**Memory Inspector and Query** |

## Prerequisites

Reading Material, heavily recommended:

- [NEAT](http://nn.cs.utexas.edu/?stanley:gecco02b)
- [HyperNEAT](https://stars.library.ucf.edu/facultybib2000/2178/)
- [Differentiable Neural Computers](https://deepmind.google/blog/differentiable-neural-computers/)

## Motivation

The GoNEAT decision engine controls arbitrary software through adapters that translate
program state into a normalized "NEAT world" and translate neural outputs back into
control signals for the rest of the program.

```
program --adapters--> normalized frames --channels--> brain
   ^                                                    |
   +------------ controls (denormalized) <--------------+
```

Because the engine only ever sees `float64` values in `[-1, 1]`, the same
training code drives a Pong paddle, a robot, a classifier, or anything else you
can express as sensors and controls.

## Features

- `engine/neat` implements genomes, historical innovation tracking (including
  homologous node splits), phenotype networks, paper-faithful crossover,
  speciation/fitness sharing/stagnation, population/epochs, and phased
  searching. It is feed-forward-only by design. Optional heterogeneous node
  activations and phased search are extensions.
- `engine/backprop` is the differentiable graph over an evolved genome, with
  MSE / cross-entropy losses and SGD+momentum / RMSProp optimizers. NEAT grows
  the topology in epoches whereas gradient descent refines the weights.
- `engine/memory` is an ADNC-inspired content-based external memory unit with
  optional ADNC initialization, linear signal projection + layer normalization,
  multi-write heads, an optional temporal-link DNC reference mode,
  deterministic snapshots, and reverse-mode step/sequence gradients for BPTT
  across content, multi-write and temporal-link modes.
  Examples also include a sequence BPTT NEAT trainer,
  evolution+gradient hybrid search, CPPN-generated projections, and an
  offline-only bidirectional controller.
- `engine/hyperneat` is the CPPN-based indirect encoding, grid/layered/evolvable
  substrate layouts, 2D (4-input) and 3D (6-input) CPPNs, threshold/LEO link
  expression, ES-HyperNEAT discovery (per-input/output quadtree placement,
  hidden-to-hidden iteration, sparse connectivity and cleanup), and CPPN
  gradient training. Substrates are feed-forward.
- `agent` is a brain-agnostic `Agent` whose `Reward` / `Punish` callbacks can
  trigger immediate gradient learning.
- `simulation` contains `World` interface, user-defined reward / punish callbacks,
  different runners, and resumable snapshots with optional auto-save.
- `adapter` contains adapters for Go's native data types. Currently this is
  `bool`, `int`, `uint`, `float32`, `float64`, `byte`, `rune`, `complex`, `time.Duration`,
  slices, maps, strings, enums, and 2D/3D positions.
- `engine/vector` contains standalone scalar and SIMD math kernels (the NEAT
  network hot path currently uses scalar loops and map-backed storage).
- `engine/random` contains a serializable PCG32 generator for reproducible runs.

## Usage: Interactive Examples

The `examples/` directory contains the human-facing browser demos.

The interactive WebAssembly point-classifier example lives in `examples/point_classifier/`.
See its [README](examples/point_classifier/README.md) for `make build` / `make serve` instructions.

The [memory inspector demo](examples/memory_inspector/README.md) is another WebAssembly app: it trains a CPPN-projected NEAT memory controller, renders the controller and CPPN graphs, visualizes the memory matrix as a heatmap, and lets you read or write a clone of the learned final memory state directly.

The [story memory demo](examples/memory_babi/README.md) is a mini bAbI-style QA app: type statements about Mary, John, or Alice and questions such as “Where is Mary?”, then inspect how each sentence changes the persistent memory unit and compare the model answer with the parsed story.

## Usage: End-to-End Scenarios

The Go-side training scenarios and their regression tests live in `e2e-tests/`.
They are part of the same module and run with the normal test suite:

```sh
go test ./e2e-tests/...
go run ./e2e-tests/xor
go run ./e2e-tests/memory_ablation
```

Reusable memory wiring, BPTT and CPPN projections live in public subpackages of
`engine/memory`. See [docs/memory.md](docs/memory.md) for details.

## Usage: Library

Minimal training loop:

```go
options := neat.DefaultOptions(4, 2)     // 4 sensors -> 2 controls
options.PopulationSize = 200
population, _ := neat.NewPopulation(options)

world := NewMyWorld(200)
sim, _ := simulation.NewSimulation(world, population, simulation.Options{
    Ticks:  600,
    DT:     1.0 / 60.0,
    Runner: simulation.ChannelRunner{},
    Reward: myReward,
})
sim.SetAutoSave("run_snapshot.json", 5)  // checkpoint to the working directory
sim.RunGenerations(context.Background(), 30)
```

## Benchmarking

`GOEXPERIMENT=simd` activates the SIMD kernel, which performs roughly 2-3x faster
than the defaulted Scalar kernel. Go 1.27 or later required.

```
make bench-xor;
make bench-phases;
make bench-vector;
```

## Testing

```sh
make test;         # unit + integration tests
make test-race;    # race detector
make test-simd;    # tests built with GOEXPERIMENT=simd
make bench-xor;    # training correctness + efficiency
make bench-phases; # search strategy comparison (slow)
```

The suite is the proof that training works and that runs are reproducible.
It contains numerical gradient checks, multi-seed XOR convergence, regression
guards, paper-conformance invariant tests for NEAT, HyperNEAT, and
ES-HyperNEAT, `InlineRunner` / `ChannelRunner` equivalence, and snapshot /
resume bit-identity tests including phases, trainers, and custom brains.

## Documentation

Disclaimer: The documentation is LLM-generated, but has been reviewed and verified to be correct.

- [Architecture](docs/architecture.md) documents packages, data flow, core types.
- [Implementation guide](docs/implementation.md) documents how to use this library.
- [Memory unit](docs/memory.md) documents the ADNC-inspired memory architecture and NEAT integration.
- [Testing and benchmarking guide](docs/testing.md) documents the correctness proofs and benchmarks.
- [Code style](docs/codestyle.md) documents the conventions enforced by `gorify`.
- [Development guide](docs/development.md) documents the toolchain, commands, and layout.

## License

This project is licensed under the [MIT License](LICENSE.txt).

