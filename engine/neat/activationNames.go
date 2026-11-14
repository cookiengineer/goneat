package neat

var activationNames = map[ActivationType]string{
	ActivationLinear:   "linear",
	ActivationSigmoid:  "sigmoid",
	ActivationTanh:     "tanh",
	ActivationReLU:     "relu",
	ActivationGaussian: "gaussian",
	ActivationSin:      "sin",
	ActivationCos:      "cos",
	ActivationAbs:      "abs",
	ActivationMult:     "mult",
	ActivationAdd:      "add",
}
