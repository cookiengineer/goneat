package benchmarks

// DefaultRunConfig returns the standard comparison settings for a strategy.
func DefaultRunConfig(task Task, strategy Strategy, seed int64, max_generations int) RunConfig {
	return RunConfig{
		Task:            task,
		Strategy:        strategy,
		Seed:            seed,
		PopulationSize:  200,
		MaxGenerations:  max_generations,
		AddLinkRate:     0.2,
		AddNodeRate:     0.1,
		SurvivalRate:    0.2,
		PhaseDuration:   15,
		StallLimit:      8,
		TrainIterations: 2,
	}
}
