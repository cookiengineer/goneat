package main

import "github.com/cookiengineer/goneat/engine/neat"
import "encoding/json"
import "testing"

func TestXORExampleSolves(t *testing.T) {

	options := neat.DefaultOptions(2, 1)
	options.Seed = 1
	population, err := neat.NewPopulation(options)

	if err == nil {

		solved := false

		for generation := 0; generation < 300; generation++ {

			if _, epoch_err := population.Epoch(neat.EvaluatorFunc(XORFitness), nil); epoch_err != nil {
				t.Fatalf("Epoch %d: %v", generation, epoch_err)
			}

			if XORSolved(population.BestGenome()) == true {

				solved = true
				break

			}

		}

		if solved != true {
			t.Fatalf("XOR was not solved within the generation budget")
		}

		// The champion must survive a JSON round trip.
		champion := population.BestGenome()
		encoded, encode_err := json.Marshal(champion)

		if encode_err == nil {

			restored := &neat.Genome{}
			decode_err := json.Unmarshal(encoded, restored)

			if decode_err == nil {

				if XORSolved(restored) != true {
					t.Fatalf("restored champion no longer solves XOR")
				}

			} else {
				t.Fatalf("Unmarshal: %v", decode_err)
			}

		} else {
			t.Fatalf("Marshal: %v", encode_err)
		}

	} else {
		t.Fatalf("NewPopulation: %v", err)
	}

}
