// Command parabola demonstrates 2D point classification with a curved,
// odd-degree decision boundary. Points (x, y) are labeled positive when they
// lie above the curve y = x^3. A straight line cannot separate the two classes,
// so the population must grow hidden nodes and use several per-node activation
// functions to bend the boundary.
//
// The demo prints the evolved activation histogram and an ASCII rendering of
// the learned boundary, and auto-saves the population to the working
// directory.
package main

import "github.com/cookiengineer/goneat/benchmarks"
import "github.com/cookiengineer/goneat/engine/neat"
import "encoding/json"
import "fmt"
import "log"
import "os"
import "sort"

const (
	gridResolution = 21
	maxGenerations = 600
	autoSaveEvery  = 25
)

// buildPopulation creates the NEAT population for the classification task.
func buildPopulation(seed int64) (*neat.Population, error) {

	options := neat.DefaultOptions(2, 1)
	options.Seed = seed
	options.PopulationSize = 200
	options.AddLinkRate = 0.2
	options.AddNodeRate = 0.1
	options.SurvivalRate = 0.2
	options.Elitism = 1
	options.StagnationLimit = 0
	return neat.NewPopulation(options)

}

// train evolves a population and returns the best genome. When save_path is
// non-empty the population is auto-saved there every autoSaveEvery generations.
func train(task *benchmarks.PolynomialClassification, seed int64, generations int, save_path string) (*neat.Population, *neat.Genome, bool) {

	population, err := buildPopulation(seed)

	if err == nil {

		solved := evolve(task, population, generations, save_path)
		return population, population.BestGenome(), solved

	} else {

		log.Fatal(err)
		return nil, nil, false

	}

}

// evolve runs the classification search and reports whether it solved the
// task within the generation budget.
func evolve(task *benchmarks.PolynomialClassification, population *neat.Population, generations int, save_path string) bool {

	solved := false

	for generation := 0; generation < generations; generation++ {

		stats, err := population.Epoch(neat.EvaluatorFunc(task.Evaluate), nil)

		if err == nil {

			autosave(population, generation, save_path)

			if stats.Generation%50 == 0 {
				fmt.Printf("gen %3d | species %2d | best %.4f | avg %.4f\n",
					stats.Generation, stats.SpeciesCount, stats.BestFitness, stats.AverageFitness)
			}

			if task.Solved(population.BestGenome()) == true {

				solved = true
				break

			}

		} else {
			log.Fatal(err)
		}

	}

	return solved

}

// autosave writes a population checkpoint when one is due.
func autosave(population *neat.Population, generation int, save_path string) {

	if save_path != "" && (generation+1)%autoSaveEvery == 0 {

		data, err := population.Encode()

		if err == nil {
			_ = os.WriteFile(save_path, data, 0o644)
		}

	}

}

// renderGrid draws the learned decision region. '#' is a positive prediction,
// '.' a negative one, and '!' a misclassification.
func renderGrid(task *benchmarks.PolynomialClassification, genome *neat.Genome, width, height int) string {

	network, err := neat.NewNetwork(genome)

	if err == nil {

		outputs := make([]float64, 1)
		rendered := ""

		for row := 0; row < height; row++ {

			y := 1 - 2*float64(row)/float64(height-1)
			line := make([]byte, 0, width+1)

			for col := 0; col < width; col++ {

				x := -1 + 2*float64(col)/float64(width-1)
				cell, ok := renderCell(network, outputs, task, x, y)

				if ok == true {
					line = append(line, cell)
				}

			}

			rendered += string(line) + "\n"

		}

		return rendered

	} else {
		return ""
	}

}

// renderCell classifies one grid point and returns its drawing character.
func renderCell(network *neat.Network, outputs []float64, task *benchmarks.PolynomialClassification, x, y float64) (byte, bool) {

	if err := network.Activate([]float64{x, y}, outputs); err == nil {

		predicted := outputs[0] >= 0.5
		actual := y >= task.Boundary(x)

		switch {

		case predicted == actual && predicted:
			return '#', true

		case predicted == actual:
			return '.', true

		default:
			return '!', true

		}

	} else {
		return 0, false
	}

}

func activationSummary(genome *neat.Genome) string {

	counts := genome.HiddenActivationCounts()
	types := make([]int, 0, len(counts))
	by_value := map[int]neat.ActivationType{}

	for activation := range counts {

		types = append(types, int(activation))
		by_value[int(activation)] = activation

	}

	sort.Ints(types)

	summary := ""

	for _, value := range types {

		activation := by_value[value]

		if summary != "" {
			summary += " "
		}

		summary += fmt.Sprintf("%s:%d", activation, counts[activation])

	}

	return summary

}

func main() {

	task := benchmarks.NewCubicBoundary(gridResolution)
	fmt.Printf("task: %s (%s), %d labeled points\n", task.Name(), task.Describe(), len(task.Points()))

	_, champion, solved := train(task, 1, maxGenerations, "parabola_population.json")
	accuracy := task.Accuracy(champion)

	fmt.Printf("solved: %v | accuracy %.4f | hidden nodes: %d | distinct activations: %d\n",
		solved, accuracy, len(champion.HiddenIDs()), champion.DistinctHiddenActivations())
	fmt.Printf("activation histogram: %s\n", activationSummary(champion))
	fmt.Println(renderGrid(task, champion, 61, 21))

	data, err := json.MarshalIndent(champion, "", "\t")

	if err == nil {

		if write_err := os.WriteFile("parabola_champion.json", data, 0o644); write_err == nil {
			fmt.Println("wrote parabola_champion.json and parabola_population.json")
		} else {
			log.Fatal(write_err)
		}

	} else {
		log.Fatal(err)
	}

}
