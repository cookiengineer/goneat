// Command memory_ablation compares evolution-only, sequence-BPTT, hybrid
// evolution+BPTT and CPPN-generated projection training on the memory tasks.
package main

import "github.com/cookiengineer/goneat/e2e-tests/internal/memorytask"
import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/hyperneat"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "fmt"
import "log"
import "math"

func delayedTask() benchmarkTask {

	options := memory.ADNCOptions(4, 1, 1, 5)
	options.MagnitudeFloor = 1e-3
	return benchmarkTask{
		Name:        "delayed-cue",
		Obs:         2,
		Actions:     2,
		Memory:      options,
		LatentCount: 9,
		LayerNorm:   false,
		Episodes: []memorytask.Episode{
			{Observations: [][]float64{{1, 0}, {0, 0}}, Target: 0, Label: "cue=0"},
			{Observations: [][]float64{{1, 1}, {0, 0}}, Target: 1, Label: "cue=1"},
		},
	}

}

func associativeTask() benchmarkTask {

	options := memory.ADNCOptions(4, 2, 1, 5)
	options.MagnitudeFloor = 1e-3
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
				result = append(result, memorytask.Episode{
					Observations: [][]float64{
						{1, -1, value_a, 0, 0},
						{1, 1, value_b, 0, 0},
						{0, 0, 0, 0, 0},
						{0, 0, 0, 1, query_key},
					},
					Target: target,
					Label:  fmt.Sprintf("a=%v b=%v q=%v", value_a, value_b, query_key),
				})

			}
		}
	}
	return benchmarkTask{
		Name:        "associative-recall",
		Obs:         5,
		Actions:     2,
		Memory:      options,
		LatentCount: 4,
		LayerNorm:   true,
		Episodes:    result,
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

func newControllerGenome(input_count, output_count int, seed int64) *neat.Genome {

	options := neat.DefaultOptions(input_count, output_count)
	options.OutputActivation = neat.ActivationLinear
	options.InitialWeightStdDev = 0.2
	tracker := neat.NewInnovationTracker(input_count, output_count)
	return neat.NewSeededGenome(options, tracker, random.New(seed))

}

func newTaskController(task benchmarkTask, seed int64, projection memory.Projection) (*memorytask.Controller, error) {
	return memorytask.NewControllerWithConfig(task.Obs, task.Actions, memorytask.ControllerConfig{
		Mode:       memorytask.ModeMemory,
		Memory:     task.Memory,
		Projection: projection,
	})
}

func defaultProjector(task benchmarkTask, seed int64) (*memory.Projector, error) {

	unit, err := memory.New(task.Memory)
	if err == nil {

		if task.LatentCount == unit.Layout().Count && task.LayerNorm == false {

			projector, err := memory.NewProjector(task.LatentCount, task.LatentCount, memory.ProjectorOptions{Seed: seed})
			if err == nil {

				for i := range projector.Weights {
					projector.Weights[i] = 0
				}
				for i := 0; i < task.LatentCount; i++ {
					projector.Weights[i*task.LatentCount+i] = 1
				}
				return projector, nil

			} else {
				return nil, err
			}

		}
		return memory.NewProjector(task.LatentCount, unit.Layout().Count, memory.ProjectorOptions{Seed: seed, LayerNorm: task.LayerNorm})

	} else {
		return nil, err
	}

}

func evaluate(controller *memorytask.Controller, genome *neat.Genome, episodes []memorytask.Episode) (float64, error) {

	network, err := neat.NewNetwork(genome)
	if err == nil {

		total := 0.0
		for _, episode := range episodes {

			actions, err := controller.Evaluate(network, episode.Observations)
			if err == nil {

				total += memorytask.AccuracyScore(episode, actions)
			} else {
				return 0, err
			}

		}
		return total / float64(len(episodes)), nil

	} else {
		return 0, err
	}

}

func newCPPN(seed int64) (*hyperneat.CPPN, error) {

	options := neat.DefaultOptions(hyperneat.CPPNInputs2D, 1)
	options.OutputActivation = neat.ActivationTanh
	options.InitialWeightStdDev = 0.4
	tracker := neat.NewInnovationTracker(hyperneat.CPPNInputs2D, 1)
	return hyperneat.NewCPPN(neat.NewSeededGenome(options, tracker, random.New(seed)))

}

func trainEvolution(task benchmarkTask, seed int64) (float64, error) {

	projector, err := defaultProjector(task, seed)
	if err == nil {

		controller, err := newTaskController(task, seed, projector)
		if err == nil {

			population, _, err := memorytask.Evolve(controller, task.Episodes, memorytask.AccuracyScore, 60, seed, 40, nil)
			if err == nil {

				return evaluate(controller, population.BestGenome(), task.Episodes)
			} else {
				return 0, err
			}

		} else {
			return 0, err
		}

	} else {
		return 0, err
	}

}

func trainBPTT(task benchmarkTask, seed int64, epochs int) (float64, error) {

	projector, err := defaultProjector(task, seed)
	if err == nil {

		controller, err := newTaskController(task, seed, projector)
		if err == nil {

			genome := newControllerGenome(controller.InputCount(), controller.OutputCount(), seed)
			trainer, err := memorytask.NewSequenceTrainer(controller, genome,
				backprop.NewTrainer(backprop.NewRMSProp(0.005, 0.9, 1e-8, 0, 1), 2),
				backprop.NewRMSProp(0.005, 0.9, 1e-8, 0, 1))
			if err == nil {

				trainer.ParameterRange = 2
				for epoch := 0; epoch < epochs; epoch++ {
					for _, episode := range task.Episodes {
						if _, err := trainer.TrainEpisode(episode.Observations, targetsFor(episode)); err != nil {
							return 0, err
						}
					}
				}
				return evaluate(controller, genome, task.Episodes)

			} else {
				return 0, err
			}

		} else {
			return 0, err
		}

	} else {
		return 0, err
	}

}

func trainHybrid(task benchmarkTask, seed int64) (float64, error) {

	projector, err := defaultProjector(task, seed)
	if err == nil {

		controller, err := newTaskController(task, seed, projector)
		if err == nil {

			population, _, err := memorytask.EvolveHybrid(controller, task.Episodes, task.Episodes,
				memorytask.AccuracyScore, memorytask.HybridConfig{
					Generations:    8,
					PopulationSize: 16,
					Seed:           seed,
					InnerSteps:     2,
					NeatRate:       0.05,
					Momentum:       0.9,
					WeightRange:    4,
				}, nil)
			if err == nil {

				return evaluate(controller, population.BestGenome(), task.Episodes)
			} else {
				return 0, err
			}

		} else {
			return 0, err
		}

	} else {
		return 0, err
	}

}

func trainCPPN(task benchmarkTask, seed int64, epochs int) (float64, error) {

	unit, err := memory.New(task.Memory)
	if err == nil {

		cppn, err := newCPPN(seed)
		if err == nil {

			projection, err := memorytask.NewCPPNProjection(cppn, task.LatentCount, unit.Layout().Count,
				memory.ProjectorOptions{Seed: seed, LayerNorm: false},
				2, backprop.NewTrainer(backprop.NewRMSProp(0.005, 0.9, 1e-8, 0, 1), 2))
			if err == nil {

				controller, err := newTaskController(task, seed, projection)
				if err == nil {

					genome := newControllerGenome(controller.InputCount(), controller.OutputCount(), seed+1)
					trainer, err := memorytask.NewSequenceTrainer(controller, genome,
						backprop.NewTrainer(backprop.NewRMSProp(0.005, 0.9, 1e-8, 0, 1), 2), nil)
					if err == nil {

						trainer.ParameterRange = 2
						for epoch := 0; epoch < epochs; epoch++ {
							for _, episode := range task.Episodes {
								if _, err := trainer.TrainEpisode(episode.Observations, targetsFor(episode)); err != nil {
									return 0, err
								}
							}
						}
						return evaluate(controller, genome, task.Episodes)

					} else {
						return 0, err
					}

				} else {
					return 0, err
				}

			} else {
				return 0, err
			}

		} else {
			return 0, err
		}

	} else {
		return 0, err
	}

}

func runComparisons() ([]comparisonRow, error) {

	tasks := []benchmarkTask{delayedTask(), associativeTask()}
	seeds := []int64{5, 11}
	rows := make([]comparisonRow, 0)

	for _, task := range tasks {

		modes := map[string]bool{"evolution": true, "bptt": true, "hybrid": true, "cppn": true}
		for _, mode := range []string{"evolution", "bptt", "hybrid", "cppn"} {
			if modes[mode] != false {

				total := 0.0
				for _, seed := range seeds {

					var score float64
					var err error
					switch mode {

					case "evolution":
						score, err = trainEvolution(task, seed)

					case "bptt":
						epochs := 60
						if task.Name == "associative-recall" {
							epochs = 120
						}
						score, err = trainBPTT(task, seed, epochs)

					case "hybrid":
						score, err = trainHybrid(task, seed)

					case "cppn":
						epochs := 60
						if task.Name == "associative-recall" {
							epochs = 120
						}
						score, err = trainCPPN(task, seed, epochs)

					}
					if err == nil {

						if math.IsNaN(score) == false && math.IsInf(score, 0) == false {

							total += score
						} else {
							return rows, fmt.Errorf("main.RunComparisons: %s/%s produced non-finite score", task.Name, mode)
						}
					} else {
						return rows, fmt.Errorf("main.RunComparisons: %s/%s seed %d: %s", task.Name, mode, seed, err.Error())
					}

				}
				rows = append(rows, comparisonRow{Task: task.Name, Mode: mode, Seeds: seeds, Score: total / float64(len(seeds))})

			} else {
				continue
			}

		}

	}
	return rows, nil

}

func main() {

	rows, err := runComparisons()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("%-20s %-12s %-8s %s\n", "task", "mode", "seeds", "mean accuracy")
	for _, row := range rows {
		fmt.Printf("%-20s %-12s %-8d %.4f\n", row.Task, row.Mode, len(row.Seeds), row.Score)
	}

}
