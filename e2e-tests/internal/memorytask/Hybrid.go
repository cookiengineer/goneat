package memorytask

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/neat"
import "errors"
import "fmt"
import "math"

// HybridConfig configures evolution with inner-loop sequence BPTT weight
// training. The projector is kept fixed (only gradients flow through it to the
// controller); controller topology is evolved and its weights are refined by
// gradient descent before fitness evaluation.
type HybridConfig struct {
	Generations    int
	PopulationSize int
	Seed           int64
	InnerSteps     int
	NeatRate       float64
	Momentum       float64
	WeightRange    float64
}

// EvolveHybrid runs NEAT evolution with per-genome BPTT weight refinement
// (Lamarckian: refined weights stay in the genome for reproduction).
func EvolveHybrid(controller *Controller, train_episodes, eval_episodes []Episode, score ScoreFunc, config HybridConfig, observer func(neat.GenerationStats)) (*neat.Population, []neat.GenerationStats, error) {

	if controller == nil {
		return nil, nil, errors.New("memorytask.EvolveHybrid: nil controller")
	}
	if len(train_episodes) == 0 || len(eval_episodes) == 0 {
		return nil, nil, errors.New("memorytask.EvolveHybrid: episodes must not be empty")
	}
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
	if err != nil {
		return nil, nil, err
	}

	history := make([]neat.GenerationStats, 0, config.Generations)
	evaluator := neat.EvaluatorFunc(func(genome *neat.Genome) (float64, error) {

		if config.InnerSteps > 0 {
			neat_trainer := backprop.NewTrainer(backprop.NewSGD(config.NeatRate, config.Momentum), config.WeightRange)
			sequence_trainer, err := NewSequenceTrainer(controller, genome, neat_trainer, nil)
			if err != nil {
				return 0, err
			}
			sequence_trainer.TrainProjector = false
			for step := 0; step < config.InnerSteps; step++ {
				for _, episode := range train_episodes {
					targets, err := finalTargets(episode)
					if err != nil {
						return 0, err
					}
					if _, err := sequence_trainer.TrainEpisode(episode.Observations, targets); err != nil {
						return 0, err
					}
				}
			}
		}

		network, err := neat.NewNetwork(genome)
		if err != nil {
			return 0, err
		}
		total := 0.0
		for _, episode := range eval_episodes {
			actions, err := controller.Evaluate(network, episode.Observations)
			if err != nil {
				return 0, err
			}
			total += score(episode, actions)
		}
		return total / float64(len(eval_episodes)), nil

	})

	for generation := 0; generation < config.Generations; generation++ {
		stats, err := population.Epoch(evaluator, nil)
		if err != nil {
			return population, history, err
		}
		if math.IsNaN(stats.BestFitness) || math.IsInf(stats.BestFitness, 0) {
			return population, history, fmt.Errorf("memorytask.EvolveHybrid: invalid best fitness %v", stats.BestFitness)
		}
		history = append(history, stats)
		if observer != nil {
			observer(stats)
		}
	}

	return population, history, nil

}

func finalTargets(episode Episode) ([]int, error) {

	if len(episode.Observations) == 0 {
		return nil, errors.New("memorytask.EvolveHybrid: episode has no observations")
	}
	targets := make([]int, len(episode.Observations))
	for i := range targets {
		targets[i] = -1
	}
	targets[len(targets)-1] = episode.Target
	return targets, nil

}
