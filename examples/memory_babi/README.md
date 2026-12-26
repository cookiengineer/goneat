# GoNEAT Story Memory — mini bAbI Example

An interactive WebAssembly demo for a small bAbI-style single-fact
question-answering task. The user writes statements about Mary, John, or Alice
and asks where someone is. Every sentence drives a persistent NEAT controller
with an ADNC-style content-addressed memory unit, and the UI shows the memory
evolving across the sentence history.

![GoNEAT Story Memory showing a five-turn story and the resulting memory answer panel](screenshot.png)

*After five turns, the model answers "Where is Mary?" and the heatmap shows the corresponding memory state.*

## Features

- Type natural template sentences such as:
  - `Mary went to the kitchen.`
  - `John is in the garden.`
  - `Mary moved to the office.`
  - `Where is Mary?`
- Synonyms (`went to`, `is in`, `moved to`) are canonicalized by a small parser
  and clearly rejected with suggestions when unsupported.
- Each statement or question is one persistent controller tick. The memory
  state is carried forward across the story and only reset by **Restart story**
  or a page reload.
- **Sentence history** records every turn with its parse, memory change, and
  model answer.
- Selecting a turn shows the memory heatmap after that sentence, changed
  cells, top write/read slots, usage, weightings, the model's answer
  distribution, and the parsed-story truth for comparison.
- **Undo last** removes the last turn and deterministically replays the
  remaining story through the same controller.
- The parsed story summary is explicitly separate from model memory: it is the
  simulator's ground truth, not the learned state.

The model reads one sentence-level observation per tick:

- one-hot person,
- one-hot place for statements,
- a query/statement flag.

This keeps the browser model small while preserving the bAbI-style structure:
write facts over a story, handle distractors and updates, then retrieve the
most recent fact for a queried person.

## Pretrained checkpoint

The demo loads a small pretrained checkpoint embedded in the Go package
(`demo/checkpoint.json`). It was trained from the deterministic dataset of 1000
two-to-five-fact stories for 100 epochs with sequence BPTT.

The checkpoint contains the NEAT controller connection weights and dense
projector parameters. Inference never changes model weights; only working
memory state changes while a story is active.

Retrain the checkpoint from scratch after changing the task or model:

```sh
go run ./e2e-tests/memory_babi -train -epochs 100 \
  -write-checkpoint examples/memory_babi/demo/checkpoint.json
```

This takes roughly half a minute natively. Rebuild the WASM module afterwards
so the embedded checkpoint is updated.

## Building and Running

Requirements: Go 1.27 or newer.

```sh
cd examples/memory_babi
make build
make serve
```

Open <http://127.0.0.1:8080>. `make build` compiles `memory_babi.wasm` and
copies the matching `wasm_exec.js` from your Go installation into `public/`.

Run the native smoke harness and regression tests:

```sh
go run ./e2e-tests/memory_babi
go test ./e2e-tests/memory_babi -count=1
```

## Architecture

The example follows the repository's interactive/e2e split:

- `examples/memory_babi/demo` contains the task generator, grammar/parser,
  session, checkpoint loading, and static server.
- `examples/memory_babi` contains the WASM bridge and static host.
- `e2e-tests/memory_babi` contains the native training/smoke harness and
  regression tests.

The session uses the public memory integration packages directly:

- `memory` for the CBMU state and equations,
- `memory/controller` for the two-pass recurrent controller and interactive
  `Step`/`Reset`,
- `memory/neatbridge` for sequence BPTT training,
- `engine/neat` and `engine/backprop` for the controller and optimizer.

No task-specific code is added to `engine/memory`.

## WASM bridge

The WASM module exposes `window.goneatMemoryBabi`. Every function returns a
JSON response object `{ "ok": true, "state": ... }` or
`{ "ok": false, "error": ... }`:

- `create(configJson)` creates a session; by default it loads the embedded
  pretrained checkpoint.
- `submit(sentence)` parses and streams one statement or question through the
  persistent story memory.
- `undo()` removes the last turn and replays the remaining story.
- `restart()` clears history, parsed facts, and working memory.
- `getState()` returns the current session state.
