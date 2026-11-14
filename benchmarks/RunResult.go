package benchmarks

import "github.com/cookiengineer/goneat/engine/neat"
import "time"

// RunResult captures the outcome of a search run.
type RunResult struct {
	Generations int
	Solved      bool
	BestFitness float64
	NodeCount   int
	Elapsed     time.Duration
	Champion    *neat.Genome
}
