# Memory Unit Architecture

This document describes the ADNC-inspired external memory unit in
`engine/memory`, how it is wired into the NEAT decision engine, and how it can
be trained with evolution, sequence BPTT, hybrid evolution+gradient search, and
CPPN-generated projections.

The memory implementation borrows from the Advanced Differentiable Neural
Computer (ADNC) repository, specifically:

- `ContentBasedMemoryUnitCell` (the default content-addressed unit),
- `MWContentMemoryUnitCell` (multi-write content-based unit),
- `DNCMemoryUnitCell` (full DNC reference with temporal links and read modes),
- ADNC's projection + layer normalization interface (`w_x`, `b_x` and
  `layer_norm`),
- ADNC's initialization convention (`InitializationADNC`),
- bypass dropout on the controller-output bypass path.

It stays deliberately separate from the NEAT genetic core. `engine/memory` does
not import `engine/neat`; reusable integration lives in public subpackages:
`engine/memory/controller` (policy-agnostic wiring), `engine/memory/neatbridge`
(NEAT graph and sequence BPTT), and `engine/memory/cppn` (generated
projections). Task-specific scoring and ablations live in the e2e scenarios.

---

## 1. Concepts

The unit is an external, addressable memory matrix `M` with `N` slots of width
`W`:

```
M : N x W          usage : N          write weighting : WH x N
read weighting : R x N                 (optional) precedence : N
(optional) link matrix : N x N
```

- `N = MemoryLength`
- `W = MemoryWidth`
- `R = ReadHeads`
- `WH = WriteHeads`

The controller does not write raw memory values by index. It emits read and
write control signals, and the unit applies content-based cosine attention,
usage-based allocation, gated erase/write updates, and reads.

Three modes share the same `Unit`, `State`, and `SignalLayout`:

1. **Content-based CBMU (default):** single write head plus content-addressed
   reads. No temporal link matrix. This is the ADNC `cbmu` variant that removes
   the `N x N` link matrix.
2. **Multi-write CBMU:** `WriteHeads > 1`. Each write head has its own keys,
   strengths, vectors, erase vectors, and gates. Allocation reserves slots
   sequentially across write heads using the write gates.
3. **Temporal-link DNC reference:** `TemporalLinks = true`, single write head.
   Adds the `N x N` link matrix, precedence vector, and three read modes per
   head (backward link, content, forward link). This exists as an ADNC/DNC
   comparison baseline.

### 1.1 Control signals

`SignalLayout` describes the flat signal vector passed to `Unit.Step`. Its
fields are offsets into that vector:

| Mode | Signals | Count |
|---|---|---|
| Single write | write key (`W`), write strength `1`, erase vector (`W`), write vector (`W`), alloc gate `1`, write gate `1`, read keys (`R*W`), read strengths `R`, free gates `R` | `(3+R)*W + 2*R + 3` |
| Multi-write | alloc gates `WH`, free gates `R`, write gates `WH`, write keys `WH*W`, write strengths `WH`, write vectors `WH*W`, erase vectors `WH*W`, read keys `R*W`, read strengths `R` | `R*(W+2) + WH*(3+3*W)` |
| Temporal-link DNC | write key (`W`), write strength `1`, erase vector (`W`), write vector (`W`), alloc gate `1`, write gate `1`, read keys (`R*W`), read strengths `R`, read modes `3*R`, free gates `R` | `(3+R)*W + 5*R + 3` |

Raw signal transformations are applied inside the unit:

- gates and erase vectors: `sigmoid(x)`
- strengths: `oneplus(x) = 1 + softplus(x)`
- read modes: `softmax` over the 3 modes per read head
- keys and vectors: raw values

Callers should use `unit.Layout()` rather than hard-coding offsets.

### 1.2 Content attention

Content weighting computes cosine similarity between a key and every memory
row, multiplies by the strength, and applies a softmax:

```
similarity(slot) = dot(key, M[slot]) / (||key|| * ||M[slot]||)
score(slot)      = similarity(slot) * strength
weight(slot)     = softmax(score)(slot)
```

Zero-norm keys or rows get similarity `0` instead of producing NaN. When
`MagnitudeFloor > 0`, row similarity is additionally multiplied by:

```
||M[slot]|| / (||M[slot]|| + MagnitudeFloor)
```

This suppresses tiny spillover writes into zero-initialized slots. `MagnitudeFloor
= 0` preserves strict ADNC cosine behavior.

### 1.3 Allocation and usage

For the single-write unit:

```
retention = product over read heads of (1 - free_gate * previous_read_weight)
usage_new = (usage + previous_write_weight - usage * previous_write_weight) * retention
allocation = least-used-first cumulative product weighting * (1 - usage_new)
```

Writes blend allocation and content addressing:

```
write_weight = write_gate * (alloc_gate * allocation + (1 - alloc_gate) * write_content)
```

Memory update:

```
M_new[slot, k] = M[slot, k] * (1 - write_weight[slot] * erase[k])
               + write_weight[slot] * write_vector[k]
```

For multiple write heads, the write weightings combine across heads:

```
erase_factor = product over write heads of (1 - write_weight[h, slot] * erase[h, k])
write_sum    = sum over write heads of write_weight[h, slot] * write_vector[h, k]
M_new[slot,k] = M[slot,k] * erase_factor + write_sum
```

Allocation reserves slots sequentially per write head using the write gate.

### 1.4 Temporal links (reference DNC mode)

The temporal-link mode adds:

```
precedence_new[j] = (1 - sum(write_weight)) * precedence[j] + write_weight[j]

link_new[i,j] = 0                                      if i == j
              = (1 - write_weight[i] - write_weight[j]) * link[i,j]
                + write_weight[i] * precedence[j]      otherwise
```

For each read head:

```
forward  = previous_read_weighting @ link_new
backward = previous_read_weighting @ link_new^T
content  = content_attention(M_new, read_key, read_strength)

read_weight = mode[backward] * backward
            + mode[content]  * content
            + mode[forward]  * forward
```

`readout = read_weight @ M_new`.

---

## 2. Package API

### 2.1 Creating a unit

```go
import "github.com/cookiengineer/goneat/engine/memory"

options := memory.Options{
    MemoryLength:   32,
    MemoryWidth:     8,
    ReadHeads:       2,
    WriteHeads:      1, // zero defaults to 1
    Seed:            7,
    Initialization:  memory.InitializationADNC,
    MagnitudeFloor:  1e-3,
}

unit, err := memory.New(options)
if err != nil {
    return err
}

state := unit.NewState()
layout := unit.Layout()
signals := make([]float64, layout.Count)
readout := make([]float64, unit.ReadoutSize())

if err := unit.Step(&state, signals, readout); err != nil {
    return err
}
```

For ADNC defaults:

```go
options := memory.ADNCOptions(64, 32, 4, 7)
options.MagnitudeFloor = 1e-3
```

`InitializationZero` starts with zero memory and zero write weighting and a
seeded normalized simplex read weighting. It is intended for empty per-incident
memory. `InitializationADNC` fills memory with `1/(N*W)` and initializes
write/read weightings with ADNC's `Uniform(0, 1/N)` convention.

### 2.2 State and snapshots

`State` contains:

- `Memory` (`N*W`)
- `Usage` (`N`)
- `WriteWeighting` (`WH*N`)
- `ReadWeighting` (`R*N`)
- optional `Precedence` (`N`) and `LinkMatrix` (`N*N`) for temporal links

`Unit.EncodeState` and `Unit.DecodeState` serialize and validate states with a
versioned format envelope. Decoding rejects wrong shapes, non-finite values, and
usage values outside `[0, 1]`.

`State.Clone` performs a deep copy. Each `Unit` reuses scratch buffers and must
not be shared concurrently across goroutines; use one unit per agent or rollout.

### 2.3 Forward and backward passes

Forward:

- `Unit.Step` updates state in place and writes readout vectors.
- `Unit.StepCached` additionally records a `StepCache`.
- `Unit.StepBackward` propagates gradients through one step, writing gradients
  for raw control signals and the previous state.
- `Unit.StepSequenceBackward` backpropagates through a sequence of cached steps.

All three cell variants are differentiable: single-write content, multi-write
content, and temporal-link DNC. Gradient checks cover every raw signal and every
previous-state component, including usage, write/read weighting, precedence, and
link matrix.

---

## 3. Projection and layer normalization

ADNC projects the controller output into memory control signals using `w_x`,
`b_x`, and optionally layer-normalizes the result. In this codebase that layer
is `memory.Projector`:

```go
projector, err := memory.NewProjector(latentCount, signalCount, memory.ProjectorOptions{
    Seed:      3,
    LayerNorm: true,
    Epsilon:   1e-6,
})
```

- Weights are Xavier-uniform, output-major.
- Layer norm normalizes over the signal dimension per tick with learnable
  `Scale` and `Beta`, matching ADNC's `_weight_input` / `layer_norm` path.
- `Apply(latent, signals)` projects forward.
- `Backward(latent, dSignals, dLatent)` accumulates gradients for weights, bias,
  scale, and beta and writes the latent gradient.
- `ZeroGradients` clears accumulated parameter gradients.

`memory.Projection` is the general contract (`LatentSize`, `SignalSize`,
`Apply`, `Backward`, `ZeroGradients`). Dense projectors and CPPN-backed
projections implement it interchangeably. `NewIdentityProjector` creates the
deterministic identity used by controllers when no projection is supplied.
`Unit.ZeroState` creates a correctly shaped all-zero state for backward passes.

---

## 4. Integration with the NEAT decision engine

The shared wiring lives in `engine/memory/controller`. Inference and training
use this same rollout implementation; a trainer requests a captured rollout
instead of duplicating the tick order. The key loop is:

```text
observation_t + previous_cell_output
        |
        v
NEAT controller network  --->  latent_t + action_logits (unused first pass)
        |
        v
Projector (optional LayerNorm)
        |
        v
memory.Unit.Step(state, signals)  --->  read_t
        |
        +--> cell_output_t = concat(read_t, latent_t)
        |
        v
NEAT action pass on [observation_t, previous_cell_output, read_t, latent_t]
        |
        v
action_t (argmax over action logits)
```

Important properties:

- `previous_cell_output` feeds back into the next tick controller input, giving
  the feed-forward NEAT network temporal state without adding cycles to the
  genome.
- The action pass sees the **current** memory readout in the same tick, matching
  ADNC's output layer consuming the current read vector.
- `BypassDropout` applies scaled dropout to the controller latent on the memory
  bypass path whenever configured. Leave it at zero for deterministic
  inference, evaluation, and tracing.
- Memory state resets at the start of every episode.
- Benchmark ablations (`ModeNoMemory`, `ModeNoRead`, `ModeNoWrite`) stay in the
  e2e task helper rather than the core controller API.

### 4.1 Controller configuration

```go
import (
    "github.com/cookiengineer/goneat/engine/memory"
    "github.com/cookiengineer/goneat/engine/memory/controller"
)

ctrl, err := controller.New(controller.Config{
    ObservationCount: obsCount,
    ActionCount:      actionCount,
    Memory:           memory.Options{ /* ... */ },
    Projection:       projector, // nil creates an identity projector
    LayerNorm:        false,
    Feedback:         true,
    BypassDropout:    0.1, // 0 disables
    DropoutSeed:      7,
})
```

`controller.Policy` is any type with input/output counts and `Activate`;
`*neat.Network` fits directly. `Run` executes a complete episode and
`Step` advances after `Reset` for interactive use. To train, request captured
rollout steps; callers interpret primary outputs themselves.

### 4.2 Evolution-only training

Use the normal NEAT population with `Population.Epoch`. The controller
configures `ActionCount + LatentCount` outputs per tick; the memory state
persists across ticks inside an episode.

Examples:

- `e2e-tests/memory_delayed_recall`
- `e2e-tests/memory_context_rule`
- `e2e-tests/memory_incident`

All use ADNC initialization with a magnitude floor and demonstrate memory
advantages over memoryless/no-read/no-write ablations.

### 4.3 Sequence BPTT training

`neatbridge.SequenceTrainer` trains a fixed NEAT topology and projector with
backpropagation through time:

```go
trainer, err := neatbridge.NewSequenceTrainer(ctrl, genome,
    backprop.NewTrainer(backprop.NewRMSProp(0.005, 0.9, 1e-8, 0, 1), 2),
    backprop.NewRMSProp(0.005, 0.9, 1e-8, 0, 1),
)
trainer.TrainProjector = true
trainer.ParameterRange = 2

for epoch := 0; epoch < epochs; epoch++ {
    for _, episode := range episodes {
        _, err = trainer.TrainEpisode(episode.Observations, targets)
    }
}
```

`targets` has one entry per tick; `-1` means no supervised action at that tick.
The trainer:

- requests a captured rollout from the shared controller implementation,
- backpropagates through the captured memory caches for state recurrence,
- backpropagates through the controller network, projector, layer norm, and
  bypass dropout,
- applies gradients to NEAT genome connection weights and projector parameters,
- provides cross-entropy convenience methods, while `Backward` accepts arbitrary
  per-tick output gradients.

Example: `e2e-tests/memory_qa` (associative key-value recall).

### 4.4 Hybrid evolution + BPTT

The e2e task helper's `EvolveHybrid` combines topology search with inner-loop
BPTT using the public sequence trainer:

- NEAT evolves controller topology and structure.
- Each genome receives inner-loop sequence BPTT weight refinement before fitness
  evaluation (Lamarckian inheritance in these examples).
- The shared projector is held fixed; gradients still flow through it into the
  controller.

Example: `e2e-tests/memory_hybrid`.

### 4.5 CPPN-generated projections

`cppn.Projection` implements `memory.Projection` and
`controller.TrainableProjection` and generates projector weights from a
HyperNEAT CPPN.
Coordinates map:

- source latent index -> X on the line `Y=0`
- target signal index -> X on the line `Y=1`
- first CPPN output (scaled) -> projector weight

```go
projection, err := cppn.NewProjection(cppnNetwork, latentCount, signalCount,
    memory.ProjectorOptions{Seed: 3}, 2, cppnTrainer)
```

Pass the projection directly to `controller.Config.Projection` and leave
`trainer.TrainProjector = true`: `TrainEpisode` backpropagates through the
projection, chains weight gradients into the CPPN, applies the CPPN optimizer,
refreshes generated weights, and updates the NEAT controller.

Example: `e2e-tests/memory_cppn`.

### 4.6 Offline bidirectional mode

The e2e task helper's `BidirectionalController` implements ADNC's offline
bidirectional structure with NEAT controllers:

- backward NEAT controller consumes the reversed observation sequence and feeds
  its latent state backward through time,
- forward NEAT controller consumes observations plus previous cell output,
- shared memory receives projected concatenation of forward and backward latents,
- actions see the current readout and combined latent.

This mode requires the complete sequence before producing actions. It is a
research/offline benchmark mode only and must not be used in causal endpoint
decisions.

---

## 5. Fidelity to ADNC

| ADNC feature | Status in `engine/memory` |
|---|---|
| Content-based CBMU equations | Implemented, gradient-checked |
| ADNC initialization (`1/(N*W)`, `Uniform(0, 1/N)`) | Implemented as `InitializationADNC` |
| Projection `w_x`, `b_x` | Implemented as `memory.Projector` |
| Layer normalization (`eps=1e-6`, scale/beta) | Implemented in `Projector` |
| Bypass dropout | Implemented in `controller.Config` |
| Usage allocation, free gates, retention | Implemented |
| Multi-write content-based cell | Implemented forward + backward |
| Temporal link matrix, precedence, read modes | Implemented forward + backward |
| Sequence BPTT | Implemented in `neatbridge.SequenceTrainer` |
| Evolution + gradient hybrid | Implemented by the e2e task helper using the public trainer |
| CPPN-generated projection | Implemented in `cppn.Projection` |
| Offline bidirectional controller | Implemented with NEAT controllers |
| LSTM controller | Replaced by feed-forward NEAT controller with cell-output feedback |
| Bidirectional online use | Not supported by design (non-causal) |
| ADNC-scale bAbI/CNN RC benchmarks | Not reproduced; small synthetic tasks only |

Deliberate deviations from strict ADNC behavior:

- zero initialization and `MagnitudeFloor` damping are available for
  zero-start/endpoint use,
- zero-norm cosine similarity returns `0` instead of NaN,
- multi-write and temporal-link modes are separate from the default CBMU path,
- temporal links currently support one write head.

---

## 6. Using memory on EDR endpoints

For the EDR decision-engine deployment profile:

- **Train offline, deploy frozen.** Evolution, BPTT, hybrid, and CPPN training
  are offline processes. Endpoint inference should not run gradient updates.
- **Causal only.** Use the forward controller path. Do not deploy
  `BidirectionalController` online.
- **Bound resources.** Choose fixed `N`, `W`, `R`, `WH` that fit the endpoint
  CPU/memory budget. The default content-based cell has no `N x N` link matrix;
  enabling `TemporalLinks` increases state to `N^2`.
- **Reset state per incident.** Memory context should not silently persist
  across unrelated sessions. Snapshot/restore is available for deliberate
  resumable workflows.
- **Treat state as untrusted input on restore.** `DecodeState` rejects wrong
  shapes, non-finite values, and invalid usage, but policy validation and
  provenance checks still belong in the safety layer.
- **Keep safety actions outside the model.** Allow/deny guardrails, confidence
  thresholds, rate limits, escalation, and rollback should remain in the
  deterministic enforcement layer described in the architecture docs.
- **Audit memory I/O.** State exposes usage, write weighting, read weighting,
  and optional links; these can be logged or analyzed when debugging decisions.
- **Start with CBMU.** Use `InitializationADNC` or zero initialization with a
  magnitude floor as appropriate, and validate memory benefit with
  no-memory/no-read/no-write ablations before enabling more complex modes.

---

## 7. Examples and benchmarks

| Example | What it demonstrates |
|---|---|
| `e2e-tests/memory_delayed_recall` | Cue recall across distractors, memory vs memoryless/ablation |
| `e2e-tests/memory_context_rule` | Context-dependent decisions from remembered state |
| `e2e-tests/memory_incident` | Synthetic EDR-style delayed context decision |
| `e2e-tests/memory_hybrid` | NEAT evolution + inner-loop sequence BPTT |
| `e2e-tests/memory_cppn` | CPPN-generated projection trained end-to-end with BPTT |
| `examples/memory_inspector` | Interactive WebAssembly learned-memory inspector: CPPN/controller graphs, memory heatmap, direct read/write probes on a learned-state clone |
| `e2e-tests/memory_inspector` | Native smoke harness and regression tests for the memory inspector demo |
| `examples/memory_babi` | Interactive mini bAbI single-fact QA: typed statements/questions, sentence history, persistent memory heatmap and answer probabilities |
| `e2e-tests/memory_babi` | Native checkpoint trainer/smoke harness and regression tests for the story-memory demo |
| `e2e-tests/memory_qa` | Associative key-value recall with sequence BPTT |
| `e2e-tests/memory_ablation` | Evolution/BPTT/hybrid/CPPN comparison across tasks |

The ablation example currently reports, with its small deterministic budgets:

```text
delayed-cue          evolution    1.0000
delayed-cue          bptt         1.0000
delayed-cue          hybrid       1.0000
delayed-cue          cppn         1.0000
associative-recall   evolution    0.8750
associative-recall   bptt         1.0000
associative-recall   hybrid       0.7500
associative-recall   cppn         1.0000
```

These are small synthetic benchmarks, not ADNC-scale bAbI/CNN RC results. Their
purpose is to verify the implementation, gradient paths, and integration
behavior.

---

## 8. Validation

Memory unit tests cover:

- initialization modes and layouts,
- write/read/erase/overwrite and usage allocation rotation,
- multi-read and multi-write behavior,
- temporal link, precedence, and read-mode equations,
- long-horizon numerical stability,
- snapshot round-trip and deterministic replay,
- finite-difference gradient checks for projector, layer norm, single-step,
  multi-step, multi-write, and temporal-link backward passes.

Integration tests cover:

- faithful current-read action timing,
- projection and layer norm wiring,
- bypass dropout determinism,
- sequence BPTT through NEAT genome weights and projector parameters,
- hybrid evolution+BPTT,
- CPPN projection gradient chaining,
- offline bidirectional non-causal behavior,
- evolution and BPTT ablations.

Run the full memory-related suite with:

```sh
go test ./engine/memory/... ./engine/backprop \
  ./e2e-tests/internal/memorytask ./e2e-tests/memory_delayed_recall \
  ./e2e-tests/memory_context_rule ./e2e-tests/memory_incident \
  ./e2e-tests/memory_hybrid ./e2e-tests/memory_cppn ./e2e-tests/memory_qa \
  ./e2e-tests/memory_ablation ./e2e-tests/memory_inspector \
  ./e2e-tests/memory_babi -count=1
```
