package memorydemo

import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"

func newControllerGenome(input_count, output_count int, seed int64) *neat.Genome {

	options := neat.DefaultOptions(input_count, output_count)
	options.Seed = seed
	options.OutputActivation = neat.ActivationLinear
	options.InitialWeightStdDev = 0.2
	tracker := neat.NewInnovationTracker(input_count, output_count)
	return neat.NewSeededGenome(options, tracker, random.New(seed))

}
