package benchmarks

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/neat"

// SupervisedTrainer trains a genome on a fixed sample set with backprop. A
// fresh optimizer is created per Train call so genomes do not share state.
type SupervisedTrainer struct {
	Loss        backprop.Loss
	Optimizer   func() backprop.Optimizer
	WeightRange float64
	Epochs      int
	Samples     []Sample
}

// Train implements neat.PhaseTrainer.
func (t *SupervisedTrainer) Train(genome *neat.Genome, iterations int) error {

	network, err := neat.NewNetwork(genome)

	if err == nil {
		return t.trainEpochs(genome, network, iterations)
	} else {
		return err
	}

}

// trainEpochs runs the supervised loop over an already built network.
func (t *SupervisedTrainer) trainEpochs(genome *neat.Genome, network *neat.Network, iterations int) error {

	optimizer := t.Optimizer

	if optimizer == nil {
		optimizer = func() backprop.Optimizer { return backprop.NewSGD(0.05, 0.9) }
	}

	loss := t.Loss

	if loss == nil {
		loss = backprop.MSELoss{}
	}

	trainer := backprop.NewTrainer(optimizer(), t.WeightRange)

	for i := 0; i < iterations; i++ {

		for _, sample := range t.Samples {

			_, learn_err := trainer.Learn(genome, network, sample.Inputs, sample.Targets, loss)

			if learn_err == nil {
				continue
			} else {
				return learn_err
			}

		}

	}

	return nil

}
