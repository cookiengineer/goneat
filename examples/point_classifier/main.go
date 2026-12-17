//go:build !js || !wasm

// Command point_classifier is a browser WebAssembly point-classification demo
// with a small host CLI fallback for headless smoke testing.
package main

import (
	"flag"
	"fmt"
	"log"
)

func main() {

	preset := flag.String("preset", DatasetXOR, "dataset preset: circle, xor, gaussians, spiral")
	points := flag.Int("points", 160, "number of preset points")
	generations := flag.Int("generations", 20, "number of evolution steps")
	backprop := flag.Int("backprop", 6, "backprop gradient steps per genome per evolve step")
	population_size := flag.Int("population", 60, "population size")
	seed := flag.Int64("seed", 1, "random seed")
	serve := flag.Bool("serve", false, "serve the WebAssembly demo through the Go static server")
	addr := flag.String("addr", "127.0.0.1:8080", "address for -serve")
	public_dir := flag.String("public", defaultPublicDir(), "static public directory for -serve")
	flag.Parse()

	if *serve == true {
		if err := runStaticServer(*public_dir, *addr); err != nil {
			log.Fatal(err)
		}
		return
	}

	config := DefaultConfig()
	config.Seed = *seed
	config.PopulationSize = *population_size
	config.BackpropIterations = *backprop
	session, err := NewSession(config)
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
