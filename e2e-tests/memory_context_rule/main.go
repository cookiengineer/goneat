// Command memory_context_rule demonstrates a NEAT controller using memory to
// apply a context-dependent rule. The same current symbol is presented under
// both contexts, but the symbol only triggers action 1 when the earlier context
// is 0. A memoryless controller is capped at 0.75.
package main

import "github.com/cookiengineer/goneat/e2e-tests/internal/memorytask"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "fmt"
import "log"

const (
	observationCount = 4 // is_context, context, is_symbol, symbol
	actionCount      = 2 // parity: 0 or 1
	defaultSeed      = int64(13)
	defaultGen       = 120
	defaultPop       = 100
)

func memoryOptions() memory.Options {
	return memory.Options{MemoryLength: 4, MemoryWidth: 1, ReadHeads: 1, Seed: 5, Initialization: memory.InitializationADNC, MagnitudeFloor: 1e-3}
}

// episodes builds context/symbol combinations. At the decision tick the
// observation only contains the symbol; the earlier context is available
// solely through the memory readout.
func episodes() []memorytask.Episode {

	result := make([]memorytask.Episode, 0, 4)
	for context := 0; context <= 1; context++ {
		for symbol := 0; symbol <= 1; symbol++ {

			observations := [][]float64{
				{1, float64(context), 0, 0},
				{0, float64(1 - context), 0, 0},
				{0, 0, 1, float64(symbol)},
			}
			result = append(result, memorytask.Episode{
				Observations: observations,
				Target:       boolInt(symbol == 1 && context == 0),
				Label:        fmt.Sprintf("context=%d symbol=%d", context, symbol),
			})

		}
	}
	return result

}

func boolInt(value bool) int {
	if value != true {

		return 0
	} else {
		return 1
	}

}

func newController(mode memorytask.Mode) (*memorytask.Controller, error) {
	return memorytask.NewController(observationCount, actionCount, memoryOptions(), mode)
}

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

	fmt.Printf("task: context-dependent rule (%d episodes)\n", len(episodes()))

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

	_, no_memory, no_memory_score, err := train(memorytask.ModeNoMemory, defaultSeed, 30, 50, nil)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("memoryless best score: %.4f | hidden nodes: %d\n", no_memory_score, len(no_memory.HiddenIDs()))

}
