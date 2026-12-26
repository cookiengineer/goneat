package memorytask

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/neat"
import "errors"
import "fmt"
import "math"

// EvolveHybrid runs NEAT evolution with per-genome BPTT weight refinement
// (Lamarckian: refined weights stay in the genome for reproduction).
func EvolveHybrid(controller *Controller, train_episodes, eval_episodes []Episode, score ScoreFunc, config HybridConfig, observer func(neat.GenerationStats)) (*neat.Population, []neat.GenerationStats, error) {

	if controller != nil {

		if len(train_episodes) != 0 && len(eval_episodes) != 0 {

			if config.PopulationSize < 2 {
				config.PopulationSize = 20
			}
			if config.Generations < 1 {
				config.Generations = 1
			}
			if config.InnerSteps < 0 {
				config.InnerSteps = 0
			}
			if config.NeatRate <= 0 {
				config.NeatRate = 0.05
			}
			if config.WeightRange <= 0 {
				config.WeightRange = 4
			}

			options := PopulationOptions(controller.InputCount(), controller.OutputCount(), config.Seed, config.PopulationSize)
			population, err := neat.NewPopulation(options)
			if err == nil {

				history := make([]neat.GenerationStats, 0, config.Generations)
				evaluator := neat.EvaluatorFunc(func(genome *neat.Genome) (float64, error) {

					if config.InnerSteps > 0 {

						neat_trainer := backprop.NewTrainer(backprop.NewSGD(config.NeatRate, config.Momentum), config.WeightRange)
						sequence_trainer, err := NewSequenceTrainer(controller, genome, neat_trainer, nil)
						if err == nil {

							sequence_trainer.TrainProjector = false
							for step := 0; step < config.InnerSteps; step++ {
								for _, episode := range train_episodes {

									targets, err := finalTargets(episode)
									if err == nil {

										if _, err := sequence_trainer.TrainEpisode(episode.Observations, targets); err == nil {
										} else {
											return 0, err
										}
									} else {
										return 0, err
									}

								}
							}

						} else {
							return 0, err
						}

					}

					network, err := neat.NewNetwork(genome)
					if err == nil {

						total := 0.0
						for _, episode := range eval_episodes {

							actions, err := controller.Evaluate(network, episode.Observations)
							if err == nil {

								total += score(episode, actions)
							} else {
								return 0, err
							}

						}
						return total / float64(len(eval_episodes)), nil

					} else {
						return 0, err
					}

				})

				for generation := 0; generation < config.Generations; generation++ {

					stats, err := population.Epoch(evaluator, nil)
					if err == nil {

						if math.IsNaN(stats.BestFitness) == false && math.IsInf(stats.BestFitness, 0) == false {

							history = append(history, stats)
							if observer != nil {
								observer(stats)
							}

						} else {
							return population, history, fmt.Errorf("memorytask.EvolveHybrid: Invalid best fitness %v", stats.BestFitness)
						}
					} else {
						return population, history, err
					}

				}

				return population, history, nil

			} else {
				return nil, nil, err
			}

		} else {
			return nil, nil, errors.New("memorytask.EvolveHybrid: episodes must not be empty")
		}
	} else {
		return nil, nil, errors.New("memorytask.EvolveHybrid: nil controller")
	}

}
