// Command memory_qa demonstrates associative key-value recall training with
// sequence BPTT: two key/value facts are written to memory, then a query key
// must read back the matching value.
package main

import "github.com/cookiengineer/goneat/e2e-tests/internal/memorytask"
import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "fmt"
import "log"

const (
	observationCount = 5 // is_write, key, value, is_query, query_key
	actionCount      = 2 // recalled value sign
	latentCount      = 4
	defaultSeed      = int64(19)
	defaultEpochs    = 120
)

func memoryOptions() memory.Options {

	options := memory.ADNCOptions(4, 2, 1, 5)
	options.MagnitudeFloor = 1e-3
	return options

}

func projectorOptions() memory.ProjectorOptions {
	return memory.ProjectorOptions{Seed: 3, LayerNorm: true}
}

// episodes stores two keyed values and queries one of the keys. Keys are fixed
// at -1 and +1; values and query key vary across all eight combinations.
func episodes() []memorytask.Episode {

	result := make([]memorytask.Episode, 0, 8)
	for _, value_a := range []float64{-1, 1} {
		for _, value_b := range []float64{-1, 1} {
			for _, query_key := range []float64{-1, 1} {

				answer := value_a
				if query_key > 0 {
					answer = value_b
				}
				target := 0
				if answer > 0 {
					target = 1
				}
				observations := [][]float64{
					{1, -1, value_a, 0, 0},
					{1, 1, value_b, 0, 0},
					{0, 0, 0, 0, 0},
					{0, 0, 0, 1, query_key},
				}
				result = append(result, memorytask.Episode{
					Observations: observations,
					Target:       target,
					Label:        fmt.Sprintf("a=%v b=%v q=%v", value_a, value_b, query_key),
				})

			}
		}
	}
	return result

}

func targetsFor(episode memorytask.Episode) []int {

	targets := make([]int, len(episode.Observations))
	for i := range targets {
		targets[i] = -1
	}
	targets[len(targets)-1] = episode.Target
	return targets

}

func newControllerGenome(input_count, output_count int, seed int64) *neat.Genome {

	options := neat.DefaultOptions(input_count, output_count)
	options.OutputActivation = neat.ActivationLinear
	options.InitialWeightStdDev = 0.2
	tracker := neat.NewInnovationTracker(input_count, output_count)
	return neat.NewSeededGenome(options, tracker, random.New(seed))

}

func newController() (*memorytask.Controller, error) {

	projector, err := memory.NewProjector(latentCount, 13, projectorOptions())
	if err == nil {

		return memorytask.NewControllerWithConfig(observationCount, actionCount, memorytask.ControllerConfig{
			Mode:      memorytask.ModeMemory,
			Memory:    memoryOptions(),
			Projector: projector,
		})
	} else {
		return nil, err
	}

}

func evaluate(controller *memorytask.Controller, genome *neat.Genome) (float64, error) {

	network, err := neat.NewNetwork(genome)
	if err == nil {

		episodes_list := episodes()
		total := 0.0
		for _, episode := range episodes_list {

			actions, err := controller.Evaluate(network, episode.Observations)
			if err == nil {

				total += memorytask.AccuracyScore(episode, actions)
			} else {
				return 0, err
			}

		}
		return total / float64(len(episodes_list)), nil

	} else {
		return 0, err
	}

}

func train(seed int64, epochs int) (*memorytask.Controller, *neat.Genome, float64, float64, float64, error) {

	controller, err := newController()
	if err == nil {

		genome := newControllerGenome(controller.InputCount(), controller.OutputCount(), seed)
		trainer, err := memorytask.NewSequenceTrainer(controller, genome,
			backprop.NewTrainer(backprop.NewRMSProp(0.005, 0.9, 1e-8, 0, 1), 2),
			backprop.NewRMSProp(0.005, 0.9, 1e-8, 0, 1))
		if err == nil {

			trainer.ParameterRange = 2

			first_loss := 0.0
			for epoch := 0; epoch < epochs; epoch++ {

				total := 0.0
				for _, episode := range episodes() {

					loss, err := trainer.TrainEpisode(episode.Observations, targetsFor(episode))
					if err == nil {

						total += loss
					} else {
						return nil, nil, 0, 0, 0, err
					}

				}
				if epoch == 0 {
					first_loss = total / float64(len(episodes()))
				}

			}
			last_loss, err := trainer.Loss(episodes()[0].Observations, targetsFor(episodes()[0]))
			if err == nil {

				accuracy, err := evaluate(controller, genome)
				if err == nil {

					return controller, genome, first_loss, last_loss, accuracy, nil
				} else {
					return nil, nil, 0, 0, 0, err
				}

			} else {
				return nil, nil, 0, 0, 0, err
			}

		} else {
			return nil, nil, 0, 0, 0, err
		}

	} else {
		return nil, nil, 0, 0, 0, err
	}

}

func main() {

	fmt.Printf("task: associative key-value recall (%d episodes)\n", len(episodes()))
	_, _, before, after, accuracy, err := train(defaultSeed, defaultEpochs)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("loss first %.4f -> final(ep0) %.4f | accuracy %.4f\n", before, after, accuracy)

}
