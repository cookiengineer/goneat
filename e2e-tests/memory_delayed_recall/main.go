// Command memory_delayed_recall demonstrates a NEAT controller using the
// content-based memory unit to remember a cue across distractors. The
// observation at the decision tick is identical for every episode, so a
// memoryless feed-forward controller cannot beat chance.
package main

import "github.com/cookiengineer/goneat/e2e-tests/internal/memorytask"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "fmt"
import "log"

const (
	observationCount = 3 // is_cue, cue_value, is_query
	actionCount      = 2 // predict cue 0 or 1
	defaultSeed      = int64(9)
	defaultGen       = 80
	defaultPop       = 80
)

func memoryOptions() memory.Options {
	return memory.Options{MemoryLength: 4, MemoryWidth: 1, ReadHeads: 1, Seed: 5, Initialization: memory.InitializationADNC, MagnitudeFloor: 1e-3}
}

// episodes builds all cue/distractor combinations. The final query
// observation is the same vector in every episode.
func episodes() []memorytask.Episode {

	patterns := [][2]float64{{0, 0}, {0, 1}, {1, 0}, {1, 1}}
	result := make([]memorytask.Episode, 0, 8)

	for cue := 0; cue <= 1; cue++ {
		for index, pattern := range patterns {

			observations := [][]float64{
				{1, float64(cue), 0},
				{0, pattern[0], 0},
				{0, pattern[1], 0},
				{0, 0, 1},
			}
			result = append(result, memorytask.Episode{
				Observations: observations,
				Target:       cue,
				Label:        fmt.Sprintf("cue=%d pattern=%d", cue, index),
			})

		}
	}
	return result

}

func newController(mode memorytask.Mode) (*memorytask.Controller, error) {
	return memorytask.NewController(observationCount, actionCount, memoryOptions(), mode)
}

// train evolves a controller in the given mode and returns the best genome
// and its verified score.
func train(mode memorytask.Mode, seed int64, generations int, population_size int, observer func(neat.GenerationStats)) (*neat.Population, *neat.Genome, float64, error) {

	controller, err := newController(mode)
	if err == nil {

		population, _, err := memorytask.Evolve(controller, episodes(), memorytask.AccuracyScore,
			generations, seed, population_size, observer)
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

	fmt.Printf("task: delayed recall across distractors (%d episodes)\n", len(episodes()))

	_, best, score, err := train(memorytask.ModeMemory, defaultSeed, defaultGen, defaultPop, func(stats neat.GenerationStats) {
		if stats.Generation%10 == 0 || stats.Generation == 1 {
			fmt.Printf("gen %3d | species %2d | best %.4f | avg %.4f\n",
				stats.Generation, stats.SpeciesCount, stats.BestFitness, stats.AverageFitness)
		}
	})
	if err != nil {
		log.Fatal(err)
	}

	fmt.Printf("memory-enabled best score: %.4f | hidden nodes: %d\n", score, len(best.HiddenIDs()))

	_, no_memory, no_memory_score, err := train(memorytask.ModeNoMemory, defaultSeed, 20, 40, nil)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("memoryless best score: %.4f | hidden nodes: %d\n", no_memory_score, len(no_memory.HiddenIDs()))

}
