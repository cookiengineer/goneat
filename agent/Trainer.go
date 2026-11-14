package agent

import "github.com/cookiengineer/goneat/engine/backprop"

// Trainer is implemented by brains that support gradient learning. Reward and
// Punish call Learn when a Training sample is supplied.
type Trainer interface {
	Learn(inputs, targets []float64, loss backprop.Loss, rate float64, iterations int) error
}
