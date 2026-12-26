package main

import "github.com/cookiengineer/goneat/e2e-tests/internal/memorytask"
import "github.com/cookiengineer/goneat/engine/neat"
import "testing"

func TestDelayedRecallMemorySolves(t *testing.T) {

	seed := int64(9)
	population, best, score, err := train(memorytask.ModeMemory, seed, 80, 80, nil)
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	if score < 0.875 {
		t.Fatalf("memory-enabled score %.4f, want at least 0.875 (best fitness %.4f)", score, population.BestGenome().Fitness)
	}
	if best == nil {
		t.Fatalf("missing best genome")
	}

}

func TestDelayedRecallMemorylessBounded(t *testing.T) {

	_, _, score, err := train(memorytask.ModeNoMemory, 9, 40, 60, nil)
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	if score > 0.5 {
		t.Fatalf("memoryless controller scored %.4f, theoretical maximum is 0.5", score)
	}

}

func TestDelayedRecallAblations(t *testing.T) {

	for _, mode := range []memorytask.Mode{memorytask.ModeNoRead, memorytask.ModeNoWrite} {

		controller, err := newController(mode)
		if err != nil {
			t.Fatalf("controller: %v", err)
		}
		population, err := neat.NewPopulation(memorytask.PopulationOptions(controller.InputCount(), controller.OutputCount(), 9, 30))
		if err != nil {
			t.Fatalf("population: %v", err)
		}
		evaluator := neat.EvaluatorFunc(func(genome *neat.Genome) (float64, error) {
			return memorytask.EvaluateGenome(controller, genome, episodes(), memorytask.AccuracyScore)
		})
		for generation := 0; generation < 20; generation++ {
			if _, err := population.Epoch(evaluator, nil); err != nil {
				t.Fatalf("epoch: %v", err)
			}
		}
		score, err := memorytask.BestScore(controller, population.BestGenome(), episodes(), memorytask.AccuracyScore)
		if err != nil {
			t.Fatalf("score: %v", err)
		}
		if score > 0.5 {
			t.Fatalf("%s scored %.4f, want at most 0.5", mode, score)
		}

	}

}

func TestDelayedRecallTraceAndSnapshot(t *testing.T) {

	controller, err := newController(memorytask.ModeMemory)
	if err != nil {
		t.Fatalf("controller: %v", err)
	}
	population, err := neat.NewPopulation(memorytask.PopulationOptions(controller.InputCount(), controller.OutputCount(), 3, 10))
	if err != nil {
		t.Fatalf("population: %v", err)
	}
	genome := population.Genomes()[0]
	network, err := neat.NewNetwork(genome)
	if err != nil {
		t.Fatalf("network: %v", err)
	}
	first_actions, first_readouts, final_state, err := controller.Trace(network, episodes()[0].Observations)
	if err != nil {
		t.Fatalf("trace: %v", err)
	}
	second_actions, second_readouts, second_state, err := controller.Trace(network, episodes()[0].Observations)
	if err != nil {
		t.Fatalf("trace replay: %v", err)
	}
	if len(first_actions) != len(episodes()[0].Observations) || len(first_readouts) != len(first_actions) {
		t.Fatalf("unexpected trace lengths")
	}
	for i := range first_actions {

		if first_actions[i] != second_actions[i] {
			t.Fatalf("action replay diverged at tick %d", i)
		}
		for j := range first_readouts[i] {
			if first_readouts[i][j] != second_readouts[i][j] {
				t.Fatalf("readout replay diverged at tick %d", i)
			}
		}

	}
	_ = final_state
	_ = second_state

}

func TestDelayedRecallMultiSeedBenchmark(t *testing.T) {

	seeds := []int64{3, 9, 21}
	total := 0.0
	for _, seed := range seeds {

		_, _, score, err := train(memorytask.ModeMemory, seed, 50, 40, nil)
		if err != nil {
			t.Fatalf("seed %d: %v", seed, err)
		}
		if score < 0.625 {
			t.Fatalf("seed %d scored %.4f, want at least 0.625", seed, score)
		}
		total += score

	}
	mean := total / float64(len(seeds))
	if mean < 0.75 {
		t.Fatalf("multi-seed mean %.4f, want at least 0.75", mean)
	}

}
