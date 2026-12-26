package pointclassifier

// DefaultConfig returns browser-friendly defaults for the demo.
func DefaultConfig() Config {
	return Config{
		Seed:                1,
		PopulationSize:      80,
		AddLinkRate:         0.25,
		AddNodeRate:         0.12,
		SurvivalRate:        0.25,
		InitialWeightStdDev: 0.6,
		LearningRate:        0.01,
		WeightDecay:         0.0001,
		GradientClip:        5.0,
		WeightRange:         6.0,
		BackpropIterations:  4,
		ConnectionPenalty:   0.03,
	}
}
