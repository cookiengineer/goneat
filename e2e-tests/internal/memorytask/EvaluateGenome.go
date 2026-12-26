package memorytask

import "github.com/cookiengineer/goneat/engine/neat"

// EvaluateGenome runs every episode and returns the mean score.
func EvaluateGenome(controller *Controller, genome *neat.Genome, episodes []Episode, score ScoreFunc) (float64, error) {

	network, err := neat.NewNetwork(genome)
	if err == nil {

		total := 0.0
		for _, episode := range episodes {

			actions, run_err := controller.Evaluate(network, episode.Observations)
			if run_err == nil {

				total += score(episode, actions)
			} else {
				return 0, run_err
			}

		}
		return total / float64(len(episodes)), nil

	} else {
		return 0, err
	}

}
