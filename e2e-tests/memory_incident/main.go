// Command memory_incident demonstrates a synthetic EDR-style decision task:
// an earlier context event (benign, malicious, or unknown) must be remembered
// until a later suspicious process event, where the controller chooses allow,
// block, or escalate. The decision observation itself is identical for all
// contexts at a given suspicion level, so a memoryless controller cannot
// recover the context.
package main

import "github.com/cookiengineer/goneat/e2e-tests/internal/memorytask"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "fmt"
import "log"

const (
	observationCount = 5 // is_context, context_benign, context_malicious, is_event, suspicious
	actionCount      = 3 // 0=allow, 1=block, 2=escalate
	actionAllow      = 0
	actionBlock      = 1
	actionEscalate   = 2
	defaultSeed      = int64(17)
	defaultGen       = 120
	defaultPop       = 120
)

const (
	contextBenign    = 0
	contextMalicious = 1
	contextUnknown   = 2
)

func memoryOptions() memory.Options {
	return memory.Options{MemoryLength: 8, MemoryWidth: 2, ReadHeads: 1, Seed: 7, Initialization: memory.InitializationADNC, MagnitudeFloor: 1e-3}
}

func actionName(action int) string {

	switch action {

	case actionAllow:
		return "allow"

	case actionBlock:
		return "block"

	case actionEscalate:
		return "escalate"

	default:
		return "unknown"

	}

}

func contextName(context int) string {

	switch context {

	case contextBenign:
		return "benign"

	case contextMalicious:
		return "malicious"

	case contextUnknown:
		return "unknown"

	default:
		return "invalid"

	}

}

func targetAction(context int) int {

	switch context {

	case contextBenign:
		return actionAllow

	case contextMalicious:
		return actionBlock

	default:
		return actionEscalate

	}

}

// episodes pairs each context with both benign and suspicious later events, so
// the later event alone carries no information about the required action.
func episodes() []memorytask.Episode {

	result := make([]memorytask.Episode, 0, 6)
	for context := 0; context <= 2; context++ {
		for suspicious := 0; suspicious <= 1; suspicious++ {

			c0, c1 := 0.0, 0.0
			if context == contextBenign {
				c0 = 1
			}
			if context == contextMalicious {
				c1 = 1
			}

			observations := [][]float64{
				{1, c0, c1, 0, 0},
				{0, 0, 0, 0, 0},
				{0, 0, 0, 1, float64(suspicious)},
			}
			result = append(result, memorytask.Episode{
				Observations: observations,
				Target:       targetAction(context),
				Label:        fmt.Sprintf("context=%s suspicious=%d", contextName(context), suspicious),
			})

		}
	}
	return result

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

	fmt.Printf("task: EDR-style delayed context decision (%d episodes)\n", len(episodes()))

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

	controller, err := newController(memorytask.ModeMemory)
	if err != nil {
		log.Fatal(err)
	}
	network, err := neat.NewNetwork(best)
	if err != nil {
		log.Fatal(err)
	}
	actions, readouts, state, err := controller.Trace(network, episodes()[0].Observations)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("trace episode %q: actions=%v final_usage=%v\n", episodes()[0].Label, actions, state.Usage)
	for tick, readout := range readouts {
		fmt.Printf("  tick %d readout=%v action=%s\n", tick, readout, actionName(actions[tick]))
	}

	_, no_memory, no_memory_score, err := train(memorytask.ModeNoMemory, defaultSeed, 40, 60, nil)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("memoryless best score: %.4f | hidden nodes: %d\n", no_memory_score, len(no_memory.HiddenIDs()))

}
