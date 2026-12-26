package hyperneat

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/neat"
import "errors"

// CPPNTrainer performs gradient training of the CPPN weights through the
// substrate it generates.
//
// The substrate weights are produced by the CPPN, so a loss on the substrate
// outputs can be differentiated back to the CPPN parameters with the chain
// rule:
//
//	dLoss/dCPPN = sum_links (dLoss/dWeight) * (dWeight/dCPPNOutput) * (dCPPNOutput/dCPPN)
//
// Each training step rebuilds the substrate from the current CPPN, backprops
// the substrate loss to its link weights, then pushes those gradients through
// the CPPN's own differentiable graph and applies them. This is the HyperNEAT
// counterpart to training a NEAT brain directly.
type CPPNTrainer struct {
	cppn      *CPPN
	layout    SubstrateLayout
	options   Options
	trainer   *backprop.Trainer
	loss      backprop.Loss
	cppnGraph *backprop.Graph
	gradient  []float64
}

// NewCPPNTrainer creates a CPPN trainer. Defaults are supplied for a nil
// trainer or loss.
func NewCPPNTrainer(cppn *CPPN, layout SubstrateLayout, options Options, trainer *backprop.Trainer, loss backprop.Loss) (*CPPNTrainer, error) {

	if cppn != nil {

		if layout != nil {

			if trainer == nil {

				weight_range := options.WeightRange * 2
				if weight_range <= 0 {
					weight_range = 6
				}
				trainer = backprop.NewTrainer(backprop.NewSGD(0.05, 0.9), weight_range)

			}
			if loss == nil {
				loss = backprop.MSELoss{}
			}
			return &CPPNTrainer{
				cppn:      cppn,
				layout:    layout,
				options:   options,
				trainer:   trainer,
				loss:      loss,
				cppnGraph: backprop.NewGraph(cppn.network),
				gradient:  make([]float64, cppn.OutputCount()),
			}, nil

		} else {
			return nil, errors.New("hyperneat.NewCPPNTrainer: nil layout")
		}

	} else {
		return nil, errors.New("hyperneat.NewCPPNTrainer: nil cppn")
	}

}

// Learn runs iterations gradient steps and returns the loss of the last step.
func (t *CPPNTrainer) Learn(inputs, targets []float64, iterations int) (float64, error) {

	if iterations < 1 {
		iterations = 1
	}
	var last float64
	for i := 0; i < iterations; i++ {

		value, err := t.step(inputs, targets)
		if err == nil {
			last = value
		} else {
			return last, err
		}

	}
	return last, nil

}

func (t *CPPNTrainer) step(inputs, targets []float64) (float64, error) {

	solver, err := NewSolver(t.layout, t.cppn, t.options)
	if err == nil {
		return t.trainFromSolver(solver, inputs, targets)
	} else if errors.Is(err, ErrNoExpressedLinks) == true {
		// A hard threshold can temporarily express no links. Treat this as a
		// no-op step rather than corrupting optimizer state or aborting training.
		return 0, nil
	} else {
		return 0, err
	}

}

// trainFromSolver differentiates the substrate loss back into the CPPN and
// applies the resulting parameter gradients.
func (t *CPPNTrainer) trainFromSolver(solver *Solver, inputs, targets []float64) (float64, error) {

	loss_value, weight_gradients, err := t.substrateGradients(solver, inputs, targets)
	if err == nil {

		if err := t.accumulateLinkGradients(solver, weight_gradients); err == nil {

			t.trainer.ApplyGradients(t.cppn.Genome(), t.cppnGraph.WeightGradients())
			return loss_value, nil

		} else {
			return 0, err
		}

	} else {
		return 0, err
	}

}

// substrateGradients rebuilds the substrate from the current CPPN and returns
// the loss plus dLoss/dWeight for every expressed link.
func (t *CPPNTrainer) substrateGradients(solver *Solver, inputs, targets []float64) (float64, map[int]float64, error) {

	// NOTE: The substrate is regenerated from the CPPN every step, so its
	// graph must be rebuilt to pick up the current link weights.
	substrate_graph := backprop.NewGraph(solver.Network())
	if _, err := substrate_graph.Forward(inputs); err == nil {

		if loss_value, err := substrate_graph.Backward(t.loss, targets); err == nil {
			return loss_value, substrate_graph.WeightGradients(), nil
		} else {
			return 0, nil, err
		}

	} else {
		return 0, nil, err
	}

}

// accumulateLinkGradients seeds the CPPN graph with the substrate gradients
// and accumulates dLoss/dCPPNWeight across every expressed link.
func (t *CPPNTrainer) accumulateLinkGradients(solver *Solver, weight_gradients map[int]float64) error {

	t.cppnGraph.ZeroGradients()
	for innovation, weight_gradient := range weight_gradients {

		if weight_gradient != 0 {

			if err := t.accumulateLinkGradient(solver, innovation, weight_gradient); err == nil {
				continue
			} else {
				return err
			}

		}

	}
	return nil

}

func (t *CPPNTrainer) accumulateLinkGradient(solver *Solver, innovation int, weight_gradient float64) error {

	source, target, ok := solver.LinkPoints(innovation)
	if ok == true {

		outputs, err := t.cppnGraph.Forward(t.cppn.coordinateValues(source, target))
		if err == nil {

			expression_gradients := expressWeightGradients(outputs, t.options)
			for i := range t.gradient {
				if i < len(expression_gradients) {
					t.gradient[i] = weight_gradient * expression_gradients[i]
				} else {
					t.gradient[i] = 0
				}
			}
			t.cppnGraph.AccumulateOutputGradient(t.gradient)
			return nil

		} else {
			return err
		}

	} else {
		return nil
	}

}

// Genome returns the CPPN genome being trained.
func (t *CPPNTrainer) Genome() *neat.Genome { return t.cppn.Genome() }

// Trainer returns the underlying optimizer wrapper.
func (t *CPPNTrainer) Trainer() *backprop.Trainer { return t.trainer }
