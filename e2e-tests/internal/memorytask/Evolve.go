package memorytask

import "github.com/cookiengineer/goneat/engine/neat"

// Evolve runs the population for the requested number of generations and
// returns the final population plus the per-generation statistics.
func Evolve(controller *Controller, episodes []Episode, score ScoreFunc, generations int, seed int64, population_size int, observer func(neat.GenerationStats)) (*neat.Population, []neat.GenerationStats, error) {

	options := PopulationOptions(controller.InputCount(), controller.OutputCount(), seed, population_size)
	population, err := neat.NewPopulation(options)
	if err == nil {

		history := make([]neat.GenerationStats, 0, generations)
		evaluator := neat.EvaluatorFunc(func(genome *neat.Genome) (float64, error) {
			return EvaluateGenome(controller, genome, episodes, score)
		})

		for generation := 0; generation < generations; generation++ {

			stats, epoch_err := population.Epoch(evaluator, nil)
			if epoch_err == nil {

				history = append(history, stats)
				if observer != nil {
					observer(stats)
				}

			} else {
				return population, history, epoch_err
			}

		}

		return population, history, nil

	} else {
		return nil, nil, err
	}

}
