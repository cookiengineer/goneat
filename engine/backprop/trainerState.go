package backprop

import "encoding/json"

type trainerState struct {
	Optimizer   json.RawMessage `json:"optimizer"`
	Kind        string          `json:"kind"`
	WeightRange float64         `json:"weight_range"`
}
