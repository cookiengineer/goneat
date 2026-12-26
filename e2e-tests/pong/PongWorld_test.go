package main

import "github.com/cookiengineer/goneat/agent"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/simulation"
import "context"
import "encoding/json"
import "testing"

func TestPongLearnsToTrack(t *testing.T) {

	sim, _, err := NewPongSimulation(16, 400, 10)

	if err == nil {

		// Baseline pool captured before any training.
		baseline_pool := make([]*neat.Genome, 0, 8)

		for index, genome := range sim.Population().Genomes() {

			if index >= 8 {
				break
			}

			baseline_pool = append(baseline_pool, genome.Clone())

		}

		for generation := 0; generation < 25; generation++ {

			if _, run_err := sim.RunGeneration(context.Background()); run_err != nil {
				t.Fatalf("RunGeneration %d: %v", generation, run_err)
			}

		}

		champion := sim.Population().BestGenome()

		evaluation_seeds := []int64{1, 2, 3, 4, 5}
		baseline_best := 0

		for _, genome := range baseline_pool {

			total := 0

			for _, seed := range evaluation_seeds {
				total += evaluateGenome(t, genome, 400, seed)
			}

			if total > baseline_best {
				baseline_best = total
			}

		}

		champion_hits := 0

		for _, seed := range evaluation_seeds {
			champion_hits += evaluateGenome(t, champion, 400, seed)
		}

		if champion_hits <= baseline_best {
			t.Fatalf("champion hits (%d) did not beat untrained baseline (%d)", champion_hits, baseline_best)
		}

	} else {
		t.Fatalf("NewPongSimulation: %v", err)
	}

}

func evaluateGenome(t *testing.T, genome *neat.Genome, ticks int, seed int64) int {

	t.Helper()
	world := NewPongWorld(1, ticks)
	world.Reset(seed)
	brain, err := agent.NewNEATBrain(genome)

	if err == nil {

		player := agent.NewAgent("champion", brain)
		runner := simulation.InlineRunner{}
		run_err := runner.Run(context.Background(), world, []*agent.Agent{player}, simulation.RunConfig{
			Ticks:  ticks,
			DT:     1.0 / 60.0,
			Reward: PongScoreReward,
		})

		if run_err == nil {
			return world.Hits(0)
		} else {
			t.Fatalf("evaluate: %v", run_err)
		}

	} else {
		t.Fatalf("NewNEATBrain: %v", err)
	}

	return 0

}

func TestChampionReplayIsDeterministic(t *testing.T) {

	sim, _, err := NewPongSimulation(12, 400, 21)

	if err == nil {

		for generation := 0; generation < 8; generation++ {

			if _, run_err := sim.RunGeneration(context.Background()); run_err != nil {
				t.Fatalf("RunGeneration %d: %v", generation, run_err)
			}

		}

		champion := sim.Population().BestGenome()

		hits_a := evaluateGenome(t, champion, 400, 1234)
		hits_b := evaluateGenome(t, champion, 400, 1234)

		if hits_a != hits_b {
			t.Fatalf("replay not deterministic: %d vs %d", hits_a, hits_b)
		}

		// The champion must survive serialization and replay identically.
		encoded, encode_err := json.Marshal(champion)

		if encode_err == nil {

			restored := &neat.Genome{}
			decode_err := json.Unmarshal(encoded, restored)

			if decode_err == nil {

				hits_c := evaluateGenome(t, restored, 400, 1234)

				if hits_a != hits_c {
					t.Fatalf("serialized champion replay differs: %d vs %d", hits_a, hits_c)
				}

			} else {
				t.Fatalf("Unmarshal: %v", decode_err)
			}

		} else {
			t.Fatalf("Marshal: %v", encode_err)
		}

	} else {
		t.Fatalf("NewPongSimulation: %v", err)
	}

}

func TestPongSnapshotResumeMatchesUninterrupted(t *testing.T) {

	build := func() (*simulation.Simulation, *neat.Population) {

		sim, _, err := NewPongSimulation(8, 200, 31)

		if err == nil {
			return sim, sim.Population()
		} else {

			t.Fatalf("NewPongSimulation: %v", err)
			return nil, nil

		}

	}

	continuous, continuous_population := build()

	for i := 0; i < 4; i++ {

		if _, run_err := continuous.RunGeneration(context.Background()); run_err != nil {
			t.Fatalf("continuous: %v", run_err)
		}

	}

	interrupted, _ := build()

	for i := 0; i < 2; i++ {

		if _, run_err := interrupted.RunGeneration(context.Background()); run_err != nil {
			t.Fatalf("interrupted: %v", run_err)
		}

	}

	snapshot, err := interrupted.Snapshot()

	if err == nil {

		restored, restore_err := simulation.RestoreSimulation(snapshot, NewPongWorld(8, 200))

		if restore_err == nil {

			restored.SetReward(PongReward)
			restored.SetRunner(simulation.InlineRunner{})

			for i := 0; i < 2; i++ {

				if _, run_err := restored.RunGeneration(context.Background()); run_err != nil {
					t.Fatalf("restored: %v", run_err)
				}

			}

			continuous_json, _ := json.Marshal(continuous_population.Genomes())
			restored_json, _ := json.Marshal(restored.Population().Genomes())

			if string(continuous_json) != string(restored_json) {
				t.Fatalf("restored Pong run diverged from uninterrupted run")
			}

		} else {
			t.Fatalf("RestoreSimulation: %v", restore_err)
		}

	} else {
		t.Fatalf("Snapshot: %v", err)
	}

}
