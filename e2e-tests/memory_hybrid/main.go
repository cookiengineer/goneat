// Command memory_hybrid demonstrates NEAT evolution with inner-loop sequence
// BPTT weight refinement on a delayed-cue memory task.
package main

import "github.com/cookiengineer/goneat/e2e-tests/internal/memorytask"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "fmt"
import "log"

const (
	observationCount = 2 // is_cue, cue_value
	actionCount      = 2
	defaultSeed      = int64(5)
	defaultGen       = 8
	defaultPop       = 16
	defaultInner     = 2
)

func memoryOptions() memory.Options {

	options := memory.ADNCOptions(4, 1, 1, 5)
	options.MagnitudeFloor = 1e-3
	return options

}

func episodes() []memorytask.Episode {
	return []memorytask.Episode{
		{
			Observations: [][]float64{{1, 0}, {0, 0}},
			Target:       0,
			Label:        "cue=0",
		},
		{
			Observations: [][]float64{{1, 1}, {0, 0}},
			Target:       1,
			Label:        "cue=1",
		},
	}
}

func newController(mode memorytask.Mode) (*memorytask.Controller, error) {
	return memorytask.NewController(observationCount, actionCount, memoryOptions(), mode)
}

func train(seed int64, generations int, population_size int, inner_steps int, observer func(neat.GenerationStats)) (*neat.Population, *neat.Genome, float64, error) {

	controller, err := newController(memorytask.ModeMemory)
	if err == nil {

		population, _, err := memorytask.EvolveHybrid(controller, episodes(), episodes(),
			memorytask.AccuracyScore, memorytask.HybridConfig{
				Generations:    generations,
				PopulationSize: population_size,
				Seed:           seed,
				InnerSteps:     inner_steps,
				NeatRate:       0.05,
				Momentum:       0.9,
				WeightRange:    4,
			}, observer)
		if err == nil {

			best := population.BestGenome()
			score, err := memorytask.BestScore(controller, best, episodes(), memorytask.AccuracyScore)
			if err == nil {

				return population, best, score, nil
			} else {
				return nil, nil, 0, err
			}

		} else {
			return nil, nil, 0, err
		}

	} else {
		return nil, nil, 0, err
	}

}

func main() {

	fmt.Printf("task: hybrid evolution + BPTT delayed cue (%d episodes)\n", len(episodes()))
	_, best, score, err := train(defaultSeed, defaultGen, defaultPop, defaultInner, func(stats neat.GenerationStats) {
		fmt.Printf("gen %2d | species %2d | best %.4f | avg %.4f\n",
			stats.Generation, stats.SpeciesCount, stats.BestFitness, stats.AverageFitness)
	})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("hybrid best score: %.4f | hidden nodes: %d\n", score, len(best.HiddenIDs()))

}
