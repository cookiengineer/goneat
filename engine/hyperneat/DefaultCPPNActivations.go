package hyperneat

import "github.com/cookiengineer/goneat/engine/neat"

// DefaultCPPNActivations returns the coordinate-pattern activation pool
// typically used for CPPN hidden nodes, including periodic cosine functions.
func DefaultCPPNActivations() []neat.ActivationType {
	return []neat.ActivationType{
		neat.ActivationSigmoid,
		neat.ActivationTanh,
		neat.ActivationReLU,
		neat.ActivationGaussian,
		neat.ActivationSin,
		neat.ActivationCos,
		neat.ActivationAbs,
		neat.ActivationMult,
		neat.ActivationAdd,
	}
}
