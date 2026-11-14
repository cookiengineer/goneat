package neat

// defaultPhaseOptions returns the standard phased-searching configuration.
func defaultPhaseOptions() PhaseOptions {
	return PhaseOptions{
		Enabled:         false,
		Mode:            PhaseDefault,
		Duration:        10,
		StallLimit:      8,
		TrainIterations: 20,
	}
}
