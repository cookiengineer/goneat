package benchmarks

// RunConfig parameterizes a single search run.
type RunConfig struct {
	Task            Task
	Strategy        Strategy
	Seed            int64
	PopulationSize  int
	MaxGenerations  int
	AddLinkRate     float64
	AddNodeRate     float64
	SurvivalRate    float64
	PhaseDuration   int
	StallLimit      int
	TrainIterations int
}
