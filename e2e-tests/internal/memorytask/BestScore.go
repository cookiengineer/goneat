package memorytask

import "github.com/cookiengineer/goneat/engine/neat"

// BestScore evaluates a genome deterministically over the episodes.
func BestScore(controller *Controller, genome *neat.Genome, episodes []Episode, score ScoreFunc) (float64, error) {
	return EvaluateGenome(controller, genome, episodes, score)
}
