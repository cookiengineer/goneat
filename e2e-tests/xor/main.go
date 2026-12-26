// Command xor evolves a NEAT population to solve the XOR function. It
// demonstrates the core genetic engine without any simulation wiring.
package main

import "github.com/cookiengineer/goneat/engine/neat"
import "encoding/json"
import "fmt"
import "log"
import "os"

// XORPatterns are the four ground-truth cases.
var XORPatterns = [][3]float64{
	{0, 0, 0},
	{0, 1, 1},
	{1, 0, 1},
	{1, 1, 0},
}

// XORFitness scores a genome by how well it reproduces XOR. A perfect network
// scores 1.0.
func XORFitness(genome *neat.Genome) (float64, error) {

	network, err := neat.NewNetwork(genome)

	if err == nil {

		outputs := make([]float64, network.OutputCount())
		error_sum := 0.0

		for _, pattern := range XORPatterns {

			activate_err := network.Activate([]float64{pattern[0], pattern[1]}, outputs)

			if activate_err == nil {

				difference := pattern[2] - outputs[0]
				error_sum += difference * difference

			} else {
				return 0, activate_err
			}

		}

		return 1 / (1 + error_sum), nil

	} else {
		return 0, err
	}

}

// XORSolved reports whether a genome classifies all four patterns correctly.
func XORSolved(genome *neat.Genome) bool {

	network, err := neat.NewNetwork(genome)

	if err == nil {

		outputs := make([]float64, network.OutputCount())

		for _, pattern := range XORPatterns {

			activate_err := network.Activate([]float64{pattern[0], pattern[1]}, outputs)

			if activate_err == nil {

				predicted := outputs[0] >= 0.5

				if predicted != (pattern[2] == 1) {
					return false
				}

			} else {
				return false
			}

		}

		return true

	} else {
		return false
	}

}

func main() {

	options := neat.DefaultOptions(2, 1)
	options.Seed = 1
	population, err := neat.NewPopulation(options)

	if err == nil {
		evolve(population)
	} else {
		log.Fatal(err)
	}

}

// evolve runs the population until XOR is solved or the budget is exhausted.
func evolve(population *neat.Population) {

	observer := neat.ObserverFunc(func(stats neat.GenerationStats) {
		fmt.Printf("gen %3d | species %2d | best %.4f | avg %.4f\n",
			stats.Generation, stats.SpeciesCount, stats.BestFitness, stats.AverageFitness)
	})

	for generation := 0; generation < 300; generation++ {

		_, err := population.Epoch(neat.EvaluatorFunc(XORFitness), observer)

		if err == nil {

			autosave(population)

			if XORSolved(population.BestGenome()) == true {

				fmt.Printf("solved in generation %d\n", population.Generation())
				break

			}

		} else {
			log.Fatal(err)
		}

	}

	printChampion(population)

}

// autosave persists the population every tenth generation.
func autosave(population *neat.Population) {

	if population.Generation()%10 == 0 {

		data, err := population.Encode()

		if err == nil {

			if write_err := os.WriteFile("xor_population.json", data, 0o644); write_err == nil {
				return
			} else {
				log.Fatal(write_err)
			}

		}

	}

}

func printChampion(population *neat.Population) {

	champion := population.BestGenome()
	encoded, err := json.MarshalIndent(champion, "", "\t")

	if err == nil {
		fmt.Println(string(encoded))
	} else {
		log.Fatal(err)
	}

}
