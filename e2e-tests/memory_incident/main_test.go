package main

import "github.com/cookiengineer/goneat/e2e-tests/internal/memorytask"
import "github.com/cookiengineer/goneat/engine/neat"
import "math"
import "testing"

func TestIncidentMemorySolves(t *testing.T) {

	_, best, score, err := train(memorytask.ModeMemory, 17, 120, 120, nil)
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	if score < 1.0 {
		t.Fatalf("memory-enabled score %.4f, want 1.0", score)
	}
	if best == nil {
		t.Fatalf("missing best genome")
	}

}

func TestIncidentMemorylessBounded(t *testing.T) {

	_, _, score, err := train(memorytask.ModeNoMemory, 17, 50, 80, nil)
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	if score > 1.0/3.0+1e-9 {
		t.Fatalf("memoryless controller scored %.4f, theoretical maximum is 0.3333", score)
	}

}

func TestIncidentTraceFiniteAndReplayable(t *testing.T) {

	controller, err := newController(memorytask.ModeMemory)
	if err != nil {
		t.Fatalf("controller: %v", err)
	}
	population, err := neat.NewPopulation(memorytask.PopulationOptions(controller.InputCount(), controller.OutputCount(), 5, 10))
	if err != nil {
		t.Fatalf("population: %v", err)
	}
	network, err := neat.NewNetwork(population.Genomes()[0])
	if err != nil {
		t.Fatalf("network: %v", err)
	}
	episode := episodes()[0]
	actions1, readouts1, state1, err := controller.Trace(network, episode.Observations)
	if err != nil {
		t.Fatalf("trace: %v", err)
	}
	actions2, readouts2, state2, err := controller.Trace(network, episode.Observations)
	if err != nil {
		t.Fatalf("trace replay: %v", err)
	}
	if len(actions1) != len(episode.Observations) || len(readouts1) != len(actions1) {
		t.Fatalf("unexpected trace dimensions")
	}
	for i := range actions1 {

		if actions1[i] != actions2[i] {
			t.Fatalf("action replay diverged at tick %d", i)
		}
		for j := range readouts1[i] {

			if readouts1[i][j] != readouts2[i][j] {
				t.Fatalf("readout replay diverged at tick %d", i)
			}
			if math.IsNaN(readouts1[i][j]) || math.IsInf(readouts1[i][j], 0) {
				t.Fatalf("non-finite readout at tick %d", i)
			}

		}

	}
	for _, value := range state1.Memory {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			t.Fatalf("non-finite memory value")
		}
	}
	if len(state1.Memory) != 8*2 || len(state1.Usage) != 8 || len(state2.ReadWeighting) != 8 {
		t.Fatalf("unexpected state dimensions")
	}

}
