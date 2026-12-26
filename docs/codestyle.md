# Code Style

This document describes the coding conventions used throughout goneat. It
covers the general Go code style. Test-specific conventions live in
[testing.md](./testing.md).

The goal is not novelty. New code should look like it was written by the same
person who wrote the surrounding file.

## Positive Action First

The most important rule is branch ordering:

- The **positive branch** in terms of the intended logical action goes first
  and is nested.
- The `} else {` branches contain the error, failure or fallback cases.
- Do not flatten a success path into a chain of guard clauses when the same
  logic can be expressed as a nested positive branch with error branches in
  the `else` blocks.

In other words, write the thing the function is supposed to do first, and put
the failure handling below it.

```go
func (population *Population) Epoch(evaluator Evaluator, observer Observer) (GenerationStats, error) {

	if population != nil {

		if evaluator != nil {

			stats, err := population.evaluate(evaluator)

			if err == nil {

				// Positive path continues here.

				return stats, nil

			} else {
				return GenerationStats{}, fmt.Errorf("Population.Epoch: %s", err.Error())
			}

		} else {
			return GenerationStats{}, fmt.Errorf("Population.Epoch: No evaluator available.")
		}

	} else {
		return GenerationStats{}, fmt.Errorf("Population.Epoch: No population available.")
	}

}
```

Avoid writing the same function as a series of early error returns:

```go
// Do not do this when a positive nested branch is possible.

if population == nil {
	return GenerationStats{}, fmt.Errorf("Population.Epoch: No population available.")
}

if evaluator == nil {
	return GenerationStats{}, fmt.Errorf("Population.Epoch: No evaluator available.")
}

// ...
```

The success value is returned from the deepest positive branch. The matching
error is returned from the corresponding `else`.

`} else if {` chains are part of this shape and are allowed.

Early returns are permitted only for impossible states (nil receivers, missing
map entries that cannot occur), validation that must happen before any useful
work, or when nesting would exceed three levels. They are not a substitute for
the positive-first shape.

## Formatting

- Use **tabs** for indentation in Go and JSON files.
- Opening braces stay on the same line as the statement.
- A block is **non-trivial** when it contains more than one statement. For
  non-trivial blocks, put a blank line after the opening brace and before the
  matching closing brace. Single-statement blocks may stay compact.
- Separate loops, `if` blocks, variable declarations and logical sections with
  blank lines.
- Do not introduce manual column alignment. Struct field alignment is whatever
  `gofmt` produces.
- Keep function signatures and calls readable; put long argument lists one
  argument per line.

```go
if ok == true {

	result := doSomething(
		first_argument,
		second_argument,
	)

	return result, nil

} else {
	return "", fmt.Errorf("Package.Method: Nothing to do.")
}
```

## Imports

Use one import per line. Do not use parenthesized import blocks.

Project imports come first, followed by standard library imports, in one
block. Third-party imports form a separate block after one blank line. Sort
alphabetically within each group.

```go
package neat

import "github.com/cookiengineer/goneat/engine/random"
import "sort"
```

Use an alias when the package name is generic, ambiguous or would collide with
an existing identifier. Aliases use the package's parent path prefix:

```go
import engine_random "github.com/cookiengineer/goneat/engine/random"
import net_http "net/http"
import net_url "net/url"
```

In test files, `testing` is always the last standard-library import.

Blank imports are reserved for embedded assets:

```go
import _ "embed"
```

For non-test code this document is authoritative over
[testing.md](./testing.md).

## Naming

- Exported types and methods use `CamelCase`.
- Unexported helper functions use `camelCase`. Do not use `snake_case`.
- Local variables use `snake_case`.
- Acronyms follow the existing local convention rather than being rewritten
  just for style.
- Go source file names use the same spelling as the identifier they contain.
  Underscores are reserved for test files (`_test`), platform suffixes
  (`_GOOS`, `_GOARCH`) and generated assets.

Constructors and parsers are named `New<Type>` and `Parse<Type>`. Converters
that return a type are named `<Type>From<Source>`, never bare
`From<Source>`:

```go
NewGenome(...)
ParseActivation(...)
ParsePopulation(...)
TrainerFromState(...) // not FromState(...)
```

Type names are spelled-out words. Do not collapse a sequence of words into
initials: use `type Color struct`, not `type RGBA struct`. Established
initialisms are allowed when they are conventional and unambiguous: `URL`,
`HTTP`, `ID`, `IP`, `API`, `JSON`, `YAML`, `ASCII`, `ANSI`, `TTY`, `UI`,
`OS`, `CPU`, `NEAT`, `HyperNEAT`, `CPPN`, `SGD`, `SIMD`, `XOR`, `PCG32`.

Use one receiver name per type across all of its methods.

```go
func (population *Population) Genomes() []*Genome {

	genomes := make([]*Genome, len(population.genomes))

	if len(genomes) > 0 {
		copy(genomes, population.genomes)
	}

	return genomes

}
```

Use numbered suffixes when a function returns multiple related values:

```go
result1, err1 := population.First()
result2, err2 := population.Second()

if err1 == nil && err2 == nil {
	// ...
}
```

Boolean variables should read as predicates:

```go
is_running := false
has_backup := recovery.HasBackup()
```

## Booleans and Conditions

Always compare booleans explicitly. Do not use `!value` or rely on a bare
boolean value.

```go
if ok == true { ... }
if ok != true { ... }
if has_backup == false { ... }
```

Use `err == nil` for the success path:

```go
result, err := population.Epoch(evaluator, observer)

if err == nil {
	return result, nil
} else {
	return GenerationStats{}, fmt.Errorf("Population.Epoch: %s", err.Error())
}
```

For type assertions and map lookups, keep the `ok` value explicit:

```go
value, ok := arguments["name"].(string)

if ok == true {
	// ...
} else {
	// ...
}
```

## Error Handling

- Error cases belong in `} else {` branches.
- Error messages must be prefixed with the type and method name, for example
  `Population.Epoch: ...`, `Vectorizer.ApplyControls: ...`,
  `Solver.LinkPoints: ...`.
- The component prefix is mandatory, including for shared helpers. When the
  component is a parameter, build the prefix from it instead of hard-coding a
  different name:

  ```go
  return "", fmt.Errorf("%s.%s: Invalid path \"%s\".", component, method, path)
  ```

- Never return a bare lowercase message such as `invalid command ...`.
- Keep error messages deterministic and short.
- Do not log an error and silently continue unless that behaviour is explicitly
  intended.
- Prefer `fmt.Errorf` with a stable message over wrapping raw host details.
- Use `%w` only when a caller must inspect the cause with `errors.Is` or
  `errors.As`. Otherwise use `%s` with a stable message.

```go
if err == nil {

	return result, nil

} else {
	return GenerationStats{}, fmt.Errorf("Population.Epoch: Cannot evaluate genome \"%d\".", genome.ID)
}
```

## Package and File Layout

- One primary type per file, named after that type: `type Genome struct` lives
  in `Genome.go`.
- All methods of a type live in that type's file, whether the receiver is a
  pointer or a value.
- Constructors and parsers are part of the type they build and live in the
  returned type's file: `NewGenome` and `NewSeededGenome` live in `Genome.go`,
  and `ParseActivation` lives in `ActivationType.go`.
- Every other free function lives in its own file named exactly after the
  function: `func CompatibilityDistance(...)` lives in
  `CompatibilityDistance.go`.
- Every other type lives in its own file named exactly after the type:
  `type Species struct` lives in `Species.go`.
- Unexported implementation-detail types live in their own lowercase file
  named after the type, for example `type phaseController struct` lives in
  `phaseController.go`.
- Unexported helpers that operate on types from the same package use a
  lowercase name and a matching lowercase file, for example `reaches` lives in
  `reaches.go`.
- When a package grows multiple related implementations (`Foo`, `Bar`, ...),
  group them into a subpackage, each in its own `Foo.go` and `Bar.go`, not as
  loose files beside each other.
- Test fixtures under `testdata/` and small helpers inside interactive demo or
  e2e scenario `main.go` files are exempt from the
  one-implementation-per-file rule.
- Platform-specific files keep their `_GOOS` or `_GOARCH` suffix, for example
  `CheckRoot_linux.go`.
- Files selected by a non-platform build tag may group implementations that
  must define the same symbol set. `engine/vector/vector_scalar.go` and
  `engine/vector/vector_simd.go` are the documented example: each file
  implements the same six kernels behind `//go:build !goexperiment.simd` and
  `//go:build goexperiment.simd`.
- Do not create a `utils/<name>` package that mirrors or duplicates an existing
  top-level package. Shared helpers have exactly one home.
- `init()` is allowed for package-level tables and registries. Keep it in the
  file that owns the data, ideally one `init()` per file.

```text
engine/neat/Genome.go                 // type Genome, NewGenome, NewSeededGenome, methods
engine/neat/Species.go                // type Species, newSpecies
engine/neat/CompatibilityDistance.go  // free function
engine/random/Rand.go                 // type Rand, New, methods
adapter/Vectorizer.go                 // type Vectorizer, NewVectorizer, methods
agent/Agent.go                        // type Agent, methods
```

Test files follow the same spelling as the file they exercise and keep the
`_test.go` suffix, for example `Genome_test.go`. Every `_test.go` file maps to a
source file with the same basename.

## Functions and Helpers

- Keep functions focused on one responsibility.
- Prefer small helper functions over deeply nested inline logic, but keep the
  positive/error branch shape intact when extracting them.
- Return the successful value from the deepest positive branch, and return the
  error from the corresponding `else`.
- Do not leave a helper in a file merely because that is where it was first
  used. Place it according to the rules below.
- Do not duplicate a helper. Extend the existing one instead.

When adding a helper, decide where it belongs:

1. If it is a method, keep it in the receiver's type file.
2. If it is `New<Type>`, `Parse<Type>` or `<Type>From<Source>`, keep it in the
   returned type's file.
3. If it operates on standard library types or is reusable across packages, put
   it in the package that owns the concept. Do not add a catch-all helper
   package.
4. Otherwise give it its own lowercase file named after the function.

## Comments

Comments are used sparingly and explain *why*, not *what*.

- Doc comments on exported identifiers are allowed and should describe
  behaviour.
- `// NOTE:` documents an important design decision, lifecycle rule or
  non-obvious constraint.
- `// TODO:` marks planned work.
- `// XXX:` marks a known workaround or debugging-only section.

Do not add comments that merely restate the code, such as `// key`,
`// Skip '='` or `// body`. When a structural section marker carries design
intent, convert it into a `// NOTE:`.

## Data and Serialization

- JSON uses tabs for indentation.
- Keep struct tags consistent with the existing type. Some fields use
  `snake_case`, others use hyphenated keys; match the surrounding file.
- Timestamps, when needed, use `time.Time` with RFC 3339 formatting. goneat
  has no separate datetime schema.
- Prefer `json.Marshal` / `json.Unmarshal` and the project parsers over ad-hoc
  string formatting.

## Concurrency

- Guard shared maps and slices with the existing mutexes.
- Keep lock scopes small.
- Do not call user callbacks or spawn subprocesses while holding a mutex.
- Treat accessors such as `Population.Genomes`, `Vectorizer.Sensors` and
  `Solver.LinkPoints` as views whose locking rules are defined by the owning
  type. Most goneat values are immutable after construction; `sync.Once` in
  `engine/vector` guards one-time SIMD setup.

## Tests

Test-specific conventions are documented in [testing.md](./testing.md). The
same branch-order rule applies to tests: put the expected case first and keep
failure assertions in the `else` branch when the expected path contains real
work.

```go
if err == nil {
	// expected path
} else {
	t.Errorf("Expected %v to be nil", err)
}
```

Fail-fast guards (`if err != nil { t.Fatalf(...) }`) and terminal assertions
are permitted as pre-continuation validation: they have no meaningful positive
branch, so the early-return exception applies.

Shared test helpers use `camelCase` and live in the relevant `_test.go` file.
They are exempt from the one-implementation-per-file rule.

## Tooling

Before finishing a change:

```bash
make fmt;
make vet;
make test;
make test-race;
make test-simd;
gorify .;
```

`gorify .` enforces these rules. The paired build-tag files
`engine/vector/vector_scalar.go` and `engine/vector/vector_simd.go` are the
documented exception.

Do not reformat unrelated files. A diff should remain focused on the change
being made.
