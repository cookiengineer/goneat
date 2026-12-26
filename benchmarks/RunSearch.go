package benchmarks

import "github.com/cookiengineer/goneat/engine/neat"
import "time"

// RunSearch evaluates a population with the given strategy until the task is
// solved or the generation budget is exhausted.
func RunSearch(config RunConfig) (RunResult, error) {

	task := config.Task
	options := neat.DefaultOptions(task.InputCount(), task.OutputCount())
	options.Seed = config.Seed
	options.PopulationSize = config.PopulationSize
	options.AddLinkRate = config.AddLinkRate
	options.AddNodeRate = config.AddNodeRate
	options.SurvivalRate = config.SurvivalRate
	options.Elitism = 1
	options.StagnationLimit = 0
	options.Phases = neat.PhaseOptions{
		Enabled:         config.Strategy.Enabled,
		Mode:            config.Strategy.Mode,
		Schedule:        config.Strategy.Schedule,
		Duration:        config.PhaseDuration,
		StallLimit:      config.StallLimit,
		TrainIterations: config.TrainIterations,
		Trainer:         task.Trainer(),
	}

	population, err := neat.NewPopulation(options)

	if err == nil {

		evaluator := neat.EvaluatorFunc(func(genome *neat.Genome) (float64, error) {
			return task.Evaluate(genome)
		})

		start := time.Now()
		result := RunResult{Generations: config.MaxGenerations}

		for generation := 0; generation < config.MaxGenerations; generation++ {

			stats, epoch_err := population.Epoch(evaluator, nil)

			if epoch_err == nil {

				if stats.BestFitness > result.BestFitness {
					result.BestFitness = stats.BestFitness
				}

				if task.Solved(population.BestGenome()) == true {

					result.Solved = true
					result.Generations = generation + 1
					break

				}

			} else {
				return RunResult{}, epoch_err
			}

		}

		result.Champion = population.BestGenome()
		result.NodeCount = len(result.Champion.Nodes)
		result.Elapsed = time.Since(start)
		return result, nil

	} else {
		return RunResult{}, err
	}

}
