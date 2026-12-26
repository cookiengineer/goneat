package main

import "github.com/cookiengineer/goneat/engine/neat"
import "context"
import "encoding/json"
import "fmt"
import "log"

// PongOptions returns the NEAT options for the Pong population.
func PongOptions(population_size int, seed int64) neat.Options {

	options := neat.DefaultOptions(pongSensorCount, 1)
	options.OutputActivation = neat.ActivationTanh
	options.PopulationSize = population_size
	options.Seed = seed
	options.AddLinkRate = 0.1
	options.AddNodeRate = 0.05
	options.SurvivalRate = 0.25
	options.Elitism = 1
	options.StagnationLimit = 0
	return options

}

func main() {

	sim, world, err := NewPongSimulation(16, 600, 7)

	if err == nil {

		// NOTE: Periodic snapshots let training be inspected or resumed from
		// the current working directory.
		sim.SetAutoSave("pong_snapshot.json", 5)

		sim.SetObserver(neat.ObserverFunc(func(stats neat.GenerationStats) {

			good, evil := world.Scores()
			fmt.Printf("gen %3d | species %2d | best %7.1f | avg %7.1f | score %d - %d\n",
				stats.Generation, stats.SpeciesCount, stats.BestFitness, stats.AverageFitness, good, evil)

		}))

		_, run_err := sim.RunGenerations(context.Background(), 30)

		if run_err == nil {

			champion := sim.Population().BestGenome()
			encoded, encode_err := json.MarshalIndent(champion, "", "\t")

			if encode_err == nil {

				fmt.Printf("champion fitness %.1f\n", champion.Fitness)
				fmt.Println(string(encoded))

			} else {
				log.Fatal(encode_err)
			}

		} else {
			log.Fatal(run_err)
		}

	} else {
		log.Fatal(err)
	}

}
