package neat

// DefaultActivations returns the activation set used for new hidden nodes.
func DefaultActivations() []ActivationType {
	return []ActivationType{
		ActivationSigmoid,
		ActivationTanh,
		ActivationReLU,
		ActivationGaussian,
		ActivationSin,
		ActivationAbs,
		ActivationMult,
		ActivationAdd,
	}
}
