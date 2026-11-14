package simulation

import "github.com/cookiengineer/goneat/engine/neat"

// alreadyEvaluated is used after a world episode has assigned fitness to every
// genome; it lets Population.Epoch perform only speciaton and reproduction.
type alreadyEvaluated struct{}

func (alreadyEvaluated) Evaluate(genome *neat.Genome) (float64, error) {
	return genome.Fitness, nil
}
