// Command point_classifier is the native smoke harness for the browser
// classifier demo. It exercises the same demo session without WebAssembly.
package main

import demo "github.com/cookiengineer/goneat/examples/point_classifier/demo"
import "flag"
import "fmt"
import "log"

func main() {

	preset := flag.String("preset", demo.DatasetXOR, "dataset preset: circle, xor, gaussians, spiral")
	points := flag.Int("points", 160, "number of preset points")
	generations := flag.Int("generations", 20, "number of evolution steps")
	backprop := flag.Int("backprop", 6, "backprop gradient steps per genome per evolve step")
	population_size := flag.Int("population", 60, "population size")
	seed := flag.Int64("seed", 1, "random seed")
	flag.Parse()

	config := demo.DefaultConfig()
	config.Seed = *seed
	config.PopulationSize = *population_size
	config.BackpropIterations = *backprop
	session, err := demo.NewSession(config)
	if err != nil {
		log.Fatal(err)
	}
	if err := session.SetPreset(*preset, *points); err != nil {
		log.Fatal(err)
	}
	for generation := 0; generation < *generations; generation++ {
		if err := session.Evolve(); err != nil {
			log.Fatal(err)
		}
	}
	state := session.State()
	fmt.Printf("dataset=%s generation=%d species=%d accuracy=%.3f",
		state.Dataset, state.Generation, state.Species, state.Stats.Accuracy)
	if state.Stats.HasTest == true {
		fmt.Printf(" test_accuracy=%.3f", state.Stats.TestAccuracy)
	}
	fmt.Printf(" nodes=%d connections=%d loss=%.4f\n",
		state.Stats.Nodes, state.Stats.Connections, state.Stats.Loss)

}
