package benchmarks

import "math"

// OpenAI Gym CartPole constants.
const (
	cartGravity         = 9.8
	cartMassCart        = 1.0
	cartMassPole        = 0.1
	cartTotalMass       = cartMassCart + cartMassPole
	cartLength          = 0.5
	cartPoleMassLength  = cartMassPole * cartLength
	cartForceMag        = 10.0
	cartTau             = 0.02
	cartXThreshold      = 2.4
	cartThetaThreshold  = 12 * 2 * math.Pi / 360
	cartTrainingSamples = 128
)
