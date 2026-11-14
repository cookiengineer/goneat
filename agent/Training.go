package agent

import "github.com/cookiengineer/goneat/engine/backprop"

// Training is one supervised sample produced by a user's Reward/Punish
// callback. Inputs and Targets are already expressed in the normalized
// [-1, 1] world, so the user fully controls the translation.
type Training struct {
	Inputs     []float64
	Targets    []float64
	Loss       backprop.Loss
	Rate       float64
	Iterations int
}
