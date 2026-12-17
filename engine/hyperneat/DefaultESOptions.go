package hyperneat

// DefaultESOptions returns sensible ES-HyperNEAT discovery defaults.
func DefaultESOptions() ESEvolvableOptions {
	return ESEvolvableOptions{
		InitialDepth:      2,
		MaximalDepth:      4,
		DivisionThreshold: 0.1,
		VarianceThreshold: 0.1,
		BandingThreshold:  0.6,
		Width:             2.0,
		Height:            2.0,
		IterationLevel:    1,
	}
}
