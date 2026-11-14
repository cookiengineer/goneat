package benchmarks

import "github.com/cookiengineer/goneat/engine/neat"

// Task is a benchmark environment.
type Task interface {
	Name() string
	InputCount() int
	OutputCount() int
	// Evaluate returns the fitness of a genome (higher is better).
	Evaluate(genome *neat.Genome) (float64, error)
	// Solved reports whether a genome provably solves the task.
	Solved(genome *neat.Genome) bool
	// Trainer returns the gradient trainer for trainable phases, or nil.
	Trainer() neat.PhaseTrainer
}
