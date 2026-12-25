package memorytask

import "github.com/cookiengineer/goneat/engine/neat"

// Episode is one scored observation sequence.
type Episode struct {
	Observations [][]float64
	Target       int
	Label        string
}

// ScoreFunc scores a rollout against an episode. Higher is better.
type ScoreFunc func(episode Episode, actions []int) float64

// AccuracyScore returns 1 when the final action matches the episode target.
func AccuracyScore(episode Episode, actions []int) float64 {

	if len(actions) == 0 {
		return 0
	}
	if actions[len(actions)-1] == episode.Target {
		return 1
	}
	return 0

}

// PopulationOptions returns NEAT options tuned for small control tasks with
// linear outputs so gates and action logits are unbounded.
func PopulationOptions(inputCount, outputCount int, seed int64, populationSize int) neat.Options {

	options := neat.DefaultOptions(inputCount, outputCount)
	options.Seed = seed
	options.PopulationSize = populationSize
	options.OutputActivation = neat.ActivationLinear
	options.InitialWeightStdDev = 0.8
	options.AddLinkRate = 0.08
	options.AddNodeRate = 0.03
	options.WeightPerturbRate = 0.8
	options.WeightPerturbPower = 0.4
	options.WeightResetRate = 0.05
	options.SurvivalRate = 0.25
	options.Elitism = 2
	options.StagnationLimit = 30
	options.CompatibilityThreshold = 3.0
	options.CompatibilityModifier = 0.2
	options.TargetSpeciesCount = 0
	return options

}

// EvaluateGenome runs every episode and returns the mean score.
func EvaluateGenome(controller *Controller, genome *neat.Genome, episodes []Episode, score ScoreFunc) (float64, error) {

	network, err := neat.NewNetwork(genome)
	if err != nil {
		return 0, err
	}
	total := 0.0
	for _, episode := range episodes {
		actions, run_err := controller.Evaluate(network, episode.Observations)
		if run_err != nil {
			return 0, run_err
		}
		total += score(episode, actions)
	}
	return total / float64(len(episodes)), nil

}

// BestScore evaluates a genome deterministically over the episodes.
func BestScore(controller *Controller, genome *neat.Genome, episodes []Episode, score ScoreFunc) (float64, error) {
	return EvaluateGenome(controller, genome, episodes, score)
}

// Evolve runs the population for the requested number of generations and
// returns the final population plus the per-generation statistics.
func Evolve(controller *Controller, episodes []Episode, score ScoreFunc, generations int, seed int64, populationSize int, observer func(neat.GenerationStats)) (*neat.Population, []neat.GenerationStats, error) {

	options := PopulationOptions(controller.InputCount(), controller.OutputCount(), seed, populationSize)
	population, err := neat.NewPopulation(options)
	if err != nil {
		return nil, nil, err
	}

	history := make([]neat.GenerationStats, 0, generations)
	evaluator := neat.EvaluatorFunc(func(genome *neat.Genome) (float64, error) {
		return EvaluateGenome(controller, genome, episodes, score)
	})

	for generation := 0; generation < generations; generation++ {
		stats, epoch_err := population.Epoch(evaluator, nil)
		if epoch_err != nil {
			return population, history, epoch_err
		}
		history = append(history, stats)
		if observer != nil {
			observer(stats)
		}
	}

	return population, history, nil

}
