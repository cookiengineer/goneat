// Command hyperneat_gradient demonstrates gradient training in HyperNEAT on a
// small retina-style detection task.
//
// It shows the two supported paths:
//
//  1. substrate weight training: once a CPPN has produced a substrate network,
//     its connection weights can be refined by ordinary backprop, and
//  2. CPPN training: the loss on the substrate outputs can be differentiated
//     all the way back to the CPPN weights that generated them.
package main

import "github.com/cookiengineer/goneat/agent"
import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/hyperneat"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "fmt"
import "log"

// object is a shape encoded as two pixels.
type object struct {
	name   string
	pixels [2]float64
}

var objects = []object{
	{name: "none", pixels: [2]float64{0, 0}},
	{name: "right", pixels: [2]float64{0, 1}},
	{name: "left", pixels: [2]float64{1, 0}},
}

const substrateInputs = 4

type sample struct {
	inputs  []float64
	targets []float64
}

// dataset builds the left/right shape detection samples.
func dataset() []sample {

	var samples []sample

	for _, left := range objects {

		for _, right := range objects {

			inputs := []float64{left.pixels[0], left.pixels[1], right.pixels[0], right.pixels[1]}
			targets := []float64{boolFloat(left.name == "left"), boolFloat(right.name == "right")}
			samples = append(samples, sample{inputs: inputs, targets: targets})

		}

	}

	return samples

}

func boolFloat(value bool) float64 {

	if value == true {
		return 1
	} else {
		return 0
	}

}

func newCPPN(seed int64) (*hyperneat.CPPN, error) {

	options := neat.DefaultOptions(hyperneat.CPPNInputs, 1)
	options.OutputActivation = neat.ActivationTanh
	options.InitialWeightStdDev = 0.6
	tracker := neat.NewInnovationTracker(hyperneat.CPPNInputs, 1)
	return hyperneat.NewCPPN(neat.NewSeededGenome(options, tracker, random.New(seed)))

}

func substrateOptions() hyperneat.Options {

	options := hyperneat.DefaultOptions()
	options.LinkThreshold = 0.0
	options.WeightRange = 1.5
	options.HiddenActivation = neat.ActivationTanh
	options.OutputActivation = neat.ActivationSigmoid
	return options

}

// datasetLoss is the mean squared error of a substrate over the task.
func datasetLoss(solver *hyperneat.Solver, samples []sample) float64 {

	outputs := make([]float64, solver.OutputCount())
	total := 0.0

	for _, sample := range samples {

		activate_err := solver.Activate(sample.inputs, outputs)

		if activate_err == nil {

			value, loss_err := backprop.MSELoss{}.Compute(outputs, sample.targets, nil)

			if loss_err == nil {
				total += value
			}

		} else {
			return total
		}

	}

	return total / float64(len(samples))

}

// runSubstrateTraining refines the substrate's own connection weights with
// backprop. It returns the task loss before and after training.
func runSubstrateTraining(seed int64, epochs int) (before, after float64, err error) {

	samples := dataset()
	layout := hyperneat.NewGridSubstrateLayout(1, substrateInputs, 2, 2)
	options := substrateOptions()

	cppn, err := newCPPN(seed)

	if err == nil {
		return learnSubstrateWeights(cppn, layout, options, samples, epochs)
	} else {
		return 0, 0, err
	}

}

// learnSubstrateWeights builds the substrate, trains its weights and measures
// the task loss before and after.
func learnSubstrateWeights(cppn *hyperneat.CPPN, layout hyperneat.SubstrateLayout, options hyperneat.Options, samples []sample, epochs int) (before, after float64, err error) {

	solver, err := hyperneat.NewSolver(layout, cppn, options)

	if err == nil {

		brain, brain_err := agent.NewHyperNeatBrain(solver, backprop.NewTrainer(backprop.NewSGD(0.1, 0.9), 4), backprop.MSELoss{})

		if brain_err == nil {

			before = datasetLoss(solver, samples)
			train_err := learnSubstrateBrain(brain, samples, epochs)

			if train_err == nil {

				after = datasetLoss(solver, samples)
				return before, after, nil

			} else {
				return before, 0, train_err
			}

		} else {
			return 0, 0, brain_err
		}

	} else {
		return 0, 0, err
	}

}

func learnSubstrateBrain(brain *agent.NEATBrain, samples []sample, epochs int) error {

	for epoch := 0; epoch < epochs; epoch++ {

		for _, sample := range samples {

			if err := brain.Learn(sample.inputs, sample.targets, backprop.MSELoss{}, 0.1, 1); err == nil {
				continue
			} else {
				return err
			}

		}

	}

	return nil

}

// runCPPNTraining differentiates the substrate loss back into the CPPN weights.
// It returns the task loss before and after training.
func runCPPNTraining(seed int64, epochs int) (before, after float64, err error) {

	samples := dataset()
	layout := hyperneat.NewGridSubstrateLayout(1, substrateInputs, 2, 2)
	options := substrateOptions()

	cppn, err := newCPPN(seed)

	if err == nil {
		return learnCppnWeights(cppn, layout, options, samples, epochs)
	} else {
		return 0, 0, err
	}

}

// learnCppnWeights builds the CPPN trainer, trains the CPPN and measures the
// substrate loss before and after.
func learnCppnWeights(cppn *hyperneat.CPPN, layout hyperneat.SubstrateLayout, options hyperneat.Options, samples []sample, epochs int) (before, after float64, err error) {

	trainer, err := hyperneat.NewCPPNTrainer(cppn, layout, options, backprop.NewTrainer(backprop.NewSGD(0.02, 0.9), 4), backprop.MSELoss{})

	if err == nil {

		solver, solver_err := hyperneat.NewSolver(layout, cppn, options)

		if solver_err == nil {

			before = datasetLoss(solver, samples)
			train_err := learnCppn(trainer, samples, epochs)

			if train_err == nil {

				after, err = rebuiltSubstrateLoss(cppn, layout, options, samples)
				return before, after, err

			} else {
				return before, 0, train_err
			}

		} else {
			return 0, 0, solver_err
		}

	} else {
		return 0, 0, err
	}

}

func learnCppn(trainer *hyperneat.CPPNTrainer, samples []sample, epochs int) error {

	for epoch := 0; epoch < epochs; epoch++ {

		for _, sample := range samples {

			if _, err := trainer.Learn(sample.inputs, sample.targets, 1); err == nil {
				continue
			} else {
				return err
			}

		}

	}

	return nil

}

// rebuiltSubstrateLoss rebuilds the substrate from the refined CPPN and
// measures the task loss.
func rebuiltSubstrateLoss(cppn *hyperneat.CPPN, layout hyperneat.SubstrateLayout, options hyperneat.Options, samples []sample) (float64, error) {

	solver, err := hyperneat.NewSolver(layout, cppn, options)

	if err == nil {
		return datasetLoss(solver, samples), nil
	} else {
		return 0, err
	}

}

func main() {

	before, after, err := runSubstrateTraining(1, 200)

	if err == nil {
		fmt.Printf("substrate training: loss %.6f -> %.6f\n", before, after)
	} else {
		log.Fatal(err)
	}

	before, after, err = runCPPNTraining(2, 150)

	if err == nil {
		fmt.Printf("cppn training:      loss %.6f -> %.6f\n", before, after)
	} else {
		log.Fatal(err)
	}

}
