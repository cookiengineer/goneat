package memorytask

import "github.com/cookiengineer/goneat/engine/memory"

// TraceStep records one faithful controller tick. It captures both NEAT
// passes, the projected raw memory signals, the memory readout and the full
// memory state immediately before and after the unit step.
type TraceStep struct {
	Tick             int
	Observation      []float64
	InputsController []float64
	InputsAction     []float64
	Latent           []float64
	Signals          []float64
	Readout          []float64
	Outputs          []float64
	Action           int
	StateBefore      memory.State
	StateAfter       memory.State
}
