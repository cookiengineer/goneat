package memorydemo

import "github.com/cookiengineer/goneat/engine/hyperneat"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"

func newCPPN(seed int64) (*hyperneat.CPPN, error) {

	options := neat.DefaultOptions(hyperneat.CPPNInputs2D, 1)
	options.Seed = seed
	options.OutputActivation = neat.ActivationTanh
	options.InitialWeightStdDev = 0.6
	tracker := neat.NewInnovationTracker(hyperneat.CPPNInputs2D, 1)
	return hyperneat.NewCPPN(neat.NewSeededGenome(options, tracker, random.New(seed)))

}
