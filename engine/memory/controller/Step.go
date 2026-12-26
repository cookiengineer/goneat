package controller

import "github.com/cookiengineer/goneat/engine/memory"

// Step is one controller tick. Forward-only calls populate Outputs and
// Readout; captured calls populate every field.
type Step struct {
	Tick             int
	Observation      []float64
	InputsController []float64
	InputsAction     []float64
	Latent           []float64
	DroppedLatent    []float64
	DropMask         []bool
	Signals          []float64
	Readout          []float64
	Outputs          []float64
	Cache            *memory.StepCache
	StateBefore      memory.State
	StateAfter       memory.State
}
