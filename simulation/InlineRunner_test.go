package simulation

import "github.com/cookiengineer/goneat/agent"
import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "context"
import "encoding/json"
import "errors"
import "reflect"
import "testing"
import "time"

func dimensionPopulation(inputs, outputs int, size int, seed int64) *neat.Population {

	options := neat.DefaultOptions(inputs, outputs)
	options.PopulationSize = size
	options.Seed = seed
	options.AddLinkRate = 0
	options.AddNodeRate = 0
	options.ToggleEnableRate = 0
	options.StagnationLimit = 0
	population, err := neat.NewPopulation(options)
	if err != nil {
		panic(err)
	}
	return population

}

type truncatedSensorWorld struct {
	*testWorld
	frames int
}

func (w *truncatedSensorWorld) Sensors() [][]float64 {

	frames := w.testWorld.Sensors()
	if w.frames < len(frames) {
		return frames[:w.frames]
	}
	return frames

}

func TestRunnersRejectMismatchedSensorFrames(t *testing.T) {

	for _, runner := range []Runner{InlineRunner{}, ChannelRunner{}} {

		population := dimensionPopulation(1, 1, 4, 9)
		world := &truncatedSensorWorld{testWorld: newTestWorld(4, 1, 1, 5), frames: 3}
		simulation, err := NewSimulation(world, population, Options{
			Ticks:  5,
			DT:     0.1,
			Seed:   1,
			Runner: runner,
		})
		if err != nil {
			t.Fatalf("NewSimulation: %v", err)
		}
		done := make(chan error, 1)
		go func() {
			done <- simulation.RunEpisode(context.Background())
		}()
		select {

		case run_err := <-done:
			if run_err == nil {
				t.Fatalf("%s accepted mismatched sensor frames", runner.Name())
			}
		case <-time.After(2 * time.Second):
			t.Fatalf("%s deadlocked on mismatched sensor frames", runner.Name())

		}

	}

}

func TestSimulationSeedControlsWorldReset(t *testing.T) {

	reset_seed := func(seed int64) int64 {

		population := dimensionPopulation(1, 1, 4, 1)
		world := newTestWorld(4, 1, 1, 5)
		simulation, err := NewSimulation(world, population, Options{Ticks: 5, DT: 0.1, Seed: seed, Runner: InlineRunner{}})
		if err != nil {
			t.Fatalf("NewSimulation: %v", err)
		}
		if err := simulation.RunEpisode(context.Background()); err != nil {
			t.Fatalf("RunEpisode: %v", err)
		}
		return world.seedUsed

	}

	first := reset_seed(111)
	second := reset_seed(222)
	if first == second {
		t.Fatalf("different Simulation seeds produced the same world reset seed %d", first)
	}

}

func TestSimulationSnapshotPreservesHistoryAndLastStats(t *testing.T) {

	population := dimensionPopulation(1, 1, 4, 5)
	world := newTestWorld(4, 1, 1, 5)
	simulation, err := NewSimulation(world, population, Options{
		Ticks:  5,
		DT:     0.1,
		Seed:   13,
		Runner: InlineRunner{},
		Reward: closenessReward,
	})
	if err != nil {
		t.Fatalf("NewSimulation: %v", err)
	}
	for generation := 0; generation < 2; generation++ {
		if _, err := simulation.RunGeneration(context.Background()); err != nil {
			t.Fatalf("RunGeneration: %v", err)
		}
	}
	snapshot, err := simulation.Snapshot()
	if err != nil {
		t.Fatalf("Snapshot: %v", err)
	}
	restored, err := RestoreSimulation(snapshot, newTestWorld(4, 1, 1, 5))
	if err != nil {
		t.Fatalf("RestoreSimulation: %v", err)
	}
	if len(restored.History()) != len(simulation.History()) {
		t.Fatalf("history length %d, want %d", len(restored.History()), len(simulation.History()))
	}
	if reflect.DeepEqual(restored.LastStats(), simulation.LastStats()) != true {
		t.Fatalf("last stats differ: %+v vs %+v", restored.LastStats(), simulation.LastStats())
	}
	restored.SetReward(closenessReward)
	restored.SetRunner(InlineRunner{})
	if _, err := restored.RunGeneration(context.Background()); err != nil {
		t.Fatalf("restored RunGeneration: %v", err)
	}
	if restored.Generation() != 3 || len(restored.History()) != 3 {
		t.Fatalf("restored generation/history = %d/%d", restored.Generation(), len(restored.History()))
	}

}

func TestSimulationCustomBrainFactorySurvivesResume(t *testing.T) {

	factory := func(genome *neat.Genome) (agent.Brain, error) {
		return agent.NewBackpropBrain(
			2,
			1,
			2,
			neat.ActivationTanh,
			backprop.NewSGD(0.9, 0.0),
			5,
			random.New(int64(genome.ID)+100),
		)
	}
	reward := func(step *StepContext, current *agent.Agent) (float64, *agent.Training) {

		index := step.AgentIndex(current.ID)
		if index < 0 {
			return 0, nil
		}
		return -step.Sensors[index][0], &agent.Training{
			Inputs:     append([]float64(nil), step.Sensors[index]...),
			Targets:    []float64{0.5},
			Rate:       0.9,
			Iterations: 2,
		}

	}
	build := func() (*Simulation, *neat.Population) {

		population := dimensionPopulation(2, 1, 4, 21)
		world := newTestWorld(4, 2, 1, 4)
		simulation, err := NewSimulation(world, population, Options{
			Ticks:        4,
			DT:           0.1,
			Seed:         7,
			Runner:       InlineRunner{},
			Reward:       reward,
			BrainFactory: factory,
		})
		if err != nil {
			t.Fatalf("NewSimulation: %v", err)
		}
		return simulation, population

	}

	continuous, continuous_population := build()
	for i := 0; i < 4; i++ {
		if _, err := continuous.RunGeneration(context.Background()); err != nil {
			t.Fatalf("continuous: %v", err)
		}
	}

	interrupted, _ := build()
	for i := 0; i < 2; i++ {
		if _, err := interrupted.RunGeneration(context.Background()); err != nil {
			t.Fatalf("interrupted: %v", err)
		}
	}
	snapshot, err := interrupted.Snapshot()
	if err != nil {
		t.Fatalf("Snapshot: %v", err)
	}
	restored, err := RestoreSimulation(snapshot, newTestWorld(4, 2, 1, 4))
	if err != nil {
		t.Fatalf("RestoreSimulation: %v", err)
	}
	restored.SetReward(reward)
	restored.SetRunner(InlineRunner{})
	restored.SetBrainFactory(factory)
	for i := 0; i < 2; i++ {
		if _, err := restored.RunGeneration(context.Background()); err != nil {
			t.Fatalf("restored: %v", err)
		}
	}
	continuous_json, _ := json.Marshal(continuous_population.Genomes())
	restored_json, _ := json.Marshal(restored.Population().Genomes())
	if string(continuous_json) != string(restored_json) {
		t.Fatalf("custom brain factory run diverged after resume")
	}

}

func TestChannelRunnerCancelReturnsPromptly(t *testing.T) {

	population := dimensionPopulation(1, 1, 4, 3)
	world := newTestWorld(4, 1, 1, 100)
	simulation, err := NewSimulation(world, population, Options{Ticks: 100, DT: 0.1, Runner: ChannelRunner{}})
	if err != nil {
		t.Fatalf("NewSimulation: %v", err)
	}
	agents, err := simulation.buildAgents()
	if err != nil {
		t.Fatalf("buildAgents: %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	done := make(chan error, 1)
	go func() {
		done <- (ChannelRunner{}).Run(ctx, world, agents, RunConfig{Ticks: 100, DT: 0.1})
	}()
	select {

	case run_err := <-done:
		if errors.Is(run_err, context.Canceled) != true {
			t.Fatalf("Run returned %v, want context.Canceled", run_err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("ChannelRunner did not return after cancellation")

	}

}
