package memorydemo

import "github.com/cookiengineer/goneat/engine/memory"

type traceRecord struct {
	Tick             int          `json:"tick"`
	Role             string       `json:"role"`
	Observation      []float64    `json:"observation"`
	InputsController []float64    `json:"inputs_controller"`
	InputsAction     []float64    `json:"inputs_action"`
	Latent           []float64    `json:"latent"`
	Signals          []float64    `json:"signals"`
	Readout          []float64    `json:"readout"`
	Outputs          []float64    `json:"outputs"`
	Action           int          `json:"action"`
	StateBefore      memory.State `json:"state_before"`
	StateAfter       memory.State `json:"state_after"`
	Graph            GraphView    `json:"graph"`
}
