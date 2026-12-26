package memorytask

import "github.com/cookiengineer/goneat/engine/neat"

// PopulationOptions returns NEAT options tuned for small control tasks with
// linear outputs so gates and action logits are unbounded.
func PopulationOptions(input_count, output_count int, seed int64, population_size int) neat.Options {

	options := neat.DefaultOptions(input_count, output_count)
	options.Seed = seed
	options.PopulationSize = population_size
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
