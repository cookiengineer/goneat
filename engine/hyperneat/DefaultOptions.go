package hyperneat

import "github.com/cookiengineer/goneat/engine/neat"

// DefaultOptions returns sensible substrate defaults.
func DefaultOptions() Options {
	return Options{
		LinkThreshold:    0.2,
		WeightRange:      3.0,
		UseLEO:           false,
		HiddenActivation: neat.ActivationSigmoid,
		OutputActivation: neat.ActivationSigmoid,
	}
}
