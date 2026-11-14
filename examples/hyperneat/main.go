// Command hyperneat demonstrates Evolvable-Substrate HyperNEAT on a small
// retina-style task: a CPPN generates the weights of a substrate that detects
// specific shapes on the left and right half of a retina.
package main

import "github.com/cookiengineer/goneat/engine/hyperneat"
import "github.com/cookiengineer/goneat/engine/neat"
import "encoding/json"
import "fmt"
import "log"
import "os"

// VisualObject is a shape encoded as two pixels.
type VisualObject struct {
	Name   string
	Pixels [2]float64
}

// RetinaObjects are the shapes the retina can see.
var RetinaObjects = []VisualObject{
	{Name: "none", Pixels: [2]float64{0, 0}},
	{Name: "right", Pixels: [2]float64{0, 1}},
	{Name: "left", Pixels: [2]float64{1, 0}},
}

// DetectionTargets says which shape each output should detect.
var DetectionTargets = [2]string{"left", "right"}

// SubstrateInputs is two pixels for the left object plus two for the right.
const SubstrateInputs = 4

// RetinaFitness evaluates a CPPN by building its substrate and scoring the
// shape-detection task. A perfect substrate scores 1.0.
func RetinaFitness(genome *neat.Genome) (float64, error) {

	cppn, err := hyperneat.NewCPPN(genome)

	if err == nil {

		solver, solver_err := retinaSolver(cppn)

		if solver_err == nil {
			return scoreRetina(solver), nil
		} else {
			return 0, nil
		}

	} else {
		return 0, nil
	}

}

// retinaSolver discovers hidden points and builds the evolvable substrate.
func retinaSolver(cppn *hyperneat.CPPN) (*hyperneat.Solver, error) {

	es_options := hyperneat.DefaultESOptions()
	es_options.InitialDepth = 2
	es_options.MaximalDepth = 3
	points, es_err := hyperneat.DiscoverHiddenPoints(cppn, es_options)

	if es_err == nil {

		layout := hyperneat.NewMappedEvolvableSubstrateLayout(SubstrateInputs, 2)
		layout.SetHiddenPoints(points)

		solver_options := hyperneat.DefaultOptions()
		solver_options.LinkThreshold = 0.0
		solver_options.OutputActivation = neat.ActivationSigmoid
		return hyperneat.NewSolver(layout, cppn, solver_options)

	} else {
		return nil, es_err
	}

}

// scoreRetina runs the substrate over every left/right shape combination. A
// failure to activate scores zero, matching the other failure paths.
func scoreRetina(solver *hyperneat.Solver) float64 {

	inputs := make([]float64, SubstrateInputs)
	outputs := make([]float64, 2)
	error_sum := 0.0
	cases := 0.0

	for _, left := range RetinaObjects {

		for _, right := range RetinaObjects {

			inputs[0], inputs[1] = left.Pixels[0], left.Pixels[1]
			inputs[2], inputs[3] = right.Pixels[0], right.Pixels[1]
			activate_err := solver.Activate(inputs, outputs)

			if activate_err == nil {

				targets := [2]float64{
					boolValue(left.Name == DetectionTargets[0]),
					boolValue(right.Name == DetectionTargets[1]),
				}
				error_sum += retinaError(outputs, targets)
				cases += 2

			} else {
				return 0
			}

		}

	}

	if cases == 0 {
		return 0
	}

	return 1 / (1 + error_sum/cases)

}

// retinaError counts the classification errors at a 0.5 threshold.
func retinaError(outputs []float64, targets [2]float64) float64 {

	total := 0.0

	for i := 0; i < 2; i++ {

		predicted := 0.0

		if outputs[i] >= 0.5 {
			predicted = 1
		}

		total += abs(predicted - targets[i])

	}

	return total

}

func boolValue(value bool) float64 {

	if value == true {
		return 1
	} else {
		return 0
	}

}

func abs(value float64) float64 {

	if value < 0 {
		return -value
	} else {
		return value
	}

}

func main() {

	options := neat.DefaultOptions(hyperneat.CPPNInputs, 1)
	options.Seed = 1
	options.OutputActivation = neat.ActivationTanh
	options.AddLinkRate = 0.12
	options.AddNodeRate = 0.06
	options.PopulationSize = 40

	population, err := neat.NewPopulation(options)

	if err == nil {
		evolve(population)
	} else {
		log.Fatal(err)
	}

}

// evolve runs the retina task for a fixed number of generations.
func evolve(population *neat.Population) {

	best := 0.0

	for generation := 0; generation < 40; generation++ {

		stats, err := population.Epoch(neat.EvaluatorFunc(RetinaFitness), nil)

		if err == nil {

			if stats.BestFitness > best {
				best = stats.BestFitness
			}

			checkpoint(population, stats.Generation)
			fmt.Printf("gen %3d | species %2d | best %.4f | avg %.4f\n",
				stats.Generation, stats.SpeciesCount, stats.BestFitness, stats.AverageFitness)

		} else {
			log.Fatal(err)
		}

	}

	printChampion(population, best)

}

// checkpoint persists the population every tenth generation.
func checkpoint(population *neat.Population, generation int) {

	if generation%10 == 0 {

		data, err := population.Encode()

		if err == nil {

			if write_err := os.WriteFile("hyperneat_population.json", data, 0o644); write_err == nil {
				return
			} else {
				log.Fatal(write_err)
			}

		}

	}

}

func printChampion(population *neat.Population, best float64) {

	champion := population.BestGenome()
	encoded, err := json.MarshalIndent(champion, "", "\t")

	if err == nil {

		fmt.Printf("best fitness %.4f\n", best)
		fmt.Println(string(encoded))

	} else {
		log.Fatal(err)
	}

}
