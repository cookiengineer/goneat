// Command memory_cppn demonstrates a CPPN-generated memory signal projector
// trained end-to-end with sequence BPTT alongside a fixed-topology NEAT
// controller.
package main

import "github.com/cookiengineer/goneat/e2e-tests/internal/memorytask"
import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/hyperneat"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/memory/controller"
import "github.com/cookiengineer/goneat/engine/memory/cppn"
import "github.com/cookiengineer/goneat/engine/memory/neatbridge"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "fmt"
import "log"

const (
	observationCount = 2 // is_cue, cue_value
	actionCount      = 2
	defaultSeed      = int64(11)
	defaultSteps     = 60
)

func memoryOptions() memory.Options {

	options := memory.ADNCOptions(4, 1, 1, 5)
	options.MagnitudeFloor = 1e-3
	return options

}

func episodes() []memorytask.Episode {
	return []memorytask.Episode{
		{Observations: [][]float64{{1, 0}, {0, 0}}, Target: 0, Label: "cue=0"},
		{Observations: [][]float64{{1, 1}, {0, 0}}, Target: 1, Label: "cue=1"},
	}
}

func targetsFor(episode memorytask.Episode) []int {

	targets := make([]int, len(episode.Observations))
	for i := range targets {
		targets[i] = -1
	}
	targets[len(targets)-1] = episode.Target
	return targets

}

func newCPPN(seed int64) (*hyperneat.CPPN, error) {

	options := neat.DefaultOptions(hyperneat.CPPNInputs2D, 1)
	options.OutputActivation = neat.ActivationTanh
	options.InitialWeightStdDev = 0.6
	tracker := neat.NewInnovationTracker(hyperneat.CPPNInputs2D, 1)
	return hyperneat.NewCPPN(neat.NewSeededGenome(options, tracker, random.New(seed)))

}

func newControllerGenome(input_count, output_count int, seed int64) *neat.Genome {

	options := neat.DefaultOptions(input_count, output_count)
	options.OutputActivation = neat.ActivationLinear
	options.InitialWeightStdDev = 0.8
	tracker := neat.NewInnovationTracker(input_count, output_count)
	return neat.NewSeededGenome(options, tracker, random.New(seed))

}

func argmax(values []float64) int {

	best := 0
	for i := 1; i < len(values); i++ {
		if values[i] > values[best] {
			best = i
		}
	}
	return best

}

func evaluate(ctrl *controller.Controller, genome *neat.Genome) (float64, error) {

	network, err := neat.NewNetwork(genome)
	if err == nil {

		total := 0.0
		for _, episode := range episodes() {

			actions := make([]int, len(episode.Observations))
			ctrl.Reset()
			for tick, observation := range episode.Observations {

				step, err := ctrl.Step(network, observation, false)
				if err == nil {

					actions[tick] = argmax(step.Outputs[:actionCount])
				} else {
					return 0, err
				}

			}
			total += memorytask.AccuracyScore(episode, actions)

		}
		return total / float64(len(episodes())), nil

	} else {
		return 0, err
	}

}

func train(seed int64, steps int) (*controller.Controller, *neat.Genome, *cppn.Projection, float64, float64, float64, error) {

	cppn_network, err := newCPPN(seed)
	if err == nil {

		layout_unit, err := memory.New(memoryOptions())
		if err == nil {

			projection, err := cppn.NewProjection(cppn_network, layout_unit.Layout().Count, layout_unit.Layout().Count,
				memory.ProjectorOptions{Seed: seed}, 2, backprop.NewTrainer(backprop.NewSGD(0.08, 0.5), 4))
			if err == nil {

				ctrl, err := controller.New(controller.Config{
					ObservationCount: observationCount,
					ActionCount:      actionCount,
					Memory:           memoryOptions(),
					Projection:       projection,
					Feedback:         true,
				})
				if err == nil {

					genome := newControllerGenome(ctrl.InputCount(), ctrl.OutputCount(), seed+1)
					trainer, err := neatbridge.NewSequenceTrainer(ctrl, genome,
						backprop.NewTrainer(backprop.NewSGD(0.08, 0.9), 4), nil)
					if err == nil {

						before, err := trainer.Loss(episodes()[0].Observations, targetsFor(episodes()[0]))
						if err == nil {

							for step := 0; step < steps; step++ {
								for _, episode := range episodes() {
									if _, err := trainer.TrainEpisode(episode.Observations, targetsFor(episode)); err != nil {
										return nil, nil, nil, 0, 0, 0, err
									}
								}
							}
							after, err := trainer.Loss(episodes()[0].Observations, targetsFor(episodes()[0]))
							if err == nil {

								accuracy, err := evaluate(ctrl, genome)
								if err == nil {

									return ctrl, genome, projection, before, after, accuracy, nil
								} else {
									return nil, nil, nil, 0, 0, 0, err
								}

							} else {
								return nil, nil, nil, 0, 0, 0, err
							}

						} else {
							return nil, nil, nil, 0, 0, 0, err
						}

					} else {
						return nil, nil, nil, 0, 0, 0, err
					}

				} else {
					return nil, nil, nil, 0, 0, 0, err
				}

			} else {
				return nil, nil, nil, 0, 0, 0, err
			}

		} else {
			return nil, nil, nil, 0, 0, 0, err
		}

	} else {
		return nil, nil, nil, 0, 0, 0, err
	}

}

func main() {

	fmt.Printf("task: CPPN-generated projection with sequence BPTT (%d episodes)\n", len(episodes()))
	_, _, _, before, after, accuracy, err := train(defaultSeed, defaultSteps)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("loss before %.4f -> after %.4f | accuracy %.4f\n", before, after, accuracy)

}
