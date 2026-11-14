package hyperneat

import "github.com/cookiengineer/goneat/engine/neat"

// Options configures substrate weight generation.
type Options struct {
	// LinkThreshold is the minimum absolute CPPN output required to express a
	// link when LEO is disabled.
	LinkThreshold float64
	// WeightRange scales generated weights; weights lie in
	// [-WeightRange, +WeightRange].
	WeightRange float64
	// UseLEO enables the Link Expression Output: a second CPPN output greater
	// than zero expresses the link, and the first output is its raw weight.
	UseLEO bool
	// HiddenActivation is the activation of generated hidden neurons.
	HiddenActivation neat.ActivationType
	// OutputActivation is the activation of output neurons.
	OutputActivation neat.ActivationType
}
