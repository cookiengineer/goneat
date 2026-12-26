package memorytask

import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "reflect"
import "testing"

func TestTraceDetailedMatchesTrace(t *testing.T) {

	projector, err := memory.NewProjector(2, 9, memory.ProjectorOptions{Seed: 3})
	if err != nil {
		t.Fatalf("NewProjector: %v", err)
	}
	controller, err := NewControllerWithConfig(1, 2, ControllerConfig{
		Mode:      ModeMemory,
		Memory:    memory.ADNCOptions(2, 1, 1, 1),
		Projector: projector,
	})
	if err != nil {
		t.Fatalf("NewControllerWithConfig: %v", err)
	}
	genome := linearGenome(controller.InputCount(), controller.OutputCount(), [][3]float64{
		{0, float64(controller.InputCount() + 1), 0.5},
		{1, float64(controller.InputCount() + 2), -0.25},
	})
	network, err := neat.NewNetwork(genome)
	if err != nil {
		t.Fatalf("NewNetwork: %v", err)
	}
	observations := [][]float64{{1}, {0}, {-1}}
	actions, readouts, final_state, err := controller.Trace(network, observations)
	if err != nil {
		t.Fatalf("Trace: %v", err)
	}
	detailed_actions, steps, err := controller.TraceDetailed(network, observations)
	if err != nil {
		t.Fatalf("TraceDetailed: %v", err)
	}
	if reflect.DeepEqual(actions, detailed_actions) == false {
		t.Fatalf("actions differ: %v vs %v", actions, detailed_actions)
	}
	if len(steps) != len(observations) {
		t.Fatalf("got %d trace steps, want %d", len(steps), len(observations))
	}
	if reflect.DeepEqual(steps[len(steps)-1].StateAfter, final_state) == false {
		t.Fatalf("final state differs from Trace")
	}
	for tick, step := range steps {

		if reflect.DeepEqual(step.Readout, readouts[tick]) == false {
			t.Fatalf("tick %d readout differs: %v vs %v", tick, step.Readout, readouts[tick])
		}
		if len(step.Signals) != controller.Layout().Count {
			t.Fatalf("tick %d has %d signals, want %d", tick, len(step.Signals), controller.Layout().Count)
		}
		if reflect.DeepEqual(step.Observation, observations[tick]) == false {
			t.Fatalf("tick %d observation differs", tick)
		}
		if tick > 0 && reflect.DeepEqual(steps[tick-1].StateAfter, step.StateBefore) == false {
			t.Fatalf("tick %d does not start from the previous final state", tick)
		}

	}

}
