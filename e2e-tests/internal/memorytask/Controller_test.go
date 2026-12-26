package memorytask

import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "testing"

func linearGenome(inputCount, outputCount int, edges [][3]float64) *neat.Genome {

	genome := &neat.Genome{}
	for i := 0; i < inputCount; i++ {
		genome.Nodes = append(genome.Nodes, neat.NodeGene{ID: i, Type: neat.NodeInput, Activation: neat.ActivationLinear})
	}
	bias_id := inputCount
	genome.Nodes = append(genome.Nodes, neat.NodeGene{ID: bias_id, Type: neat.NodeBias, Activation: neat.ActivationLinear})
	for j := 0; j < outputCount; j++ {
		genome.Nodes = append(genome.Nodes, neat.NodeGene{
			ID:         inputCount + 1 + j,
			Type:       neat.NodeOutput,
			Activation: neat.ActivationLinear,
		})
	}
	innovation := 1
	for _, edge := range edges {

		genome.Connections = append(genome.Connections, neat.ConnectionGene{
			Innovation: innovation,
			In:         int(edge[0]),
			Out:        int(edge[1]),
			Weight:     edge[2],
			Enabled:    true,
		})
		innovation++

	}
	return genome

}

func TestCurrentReadoutDrivesSameTickAction(t *testing.T) {

	projector, err := memory.NewProjector(1, 9, memory.ProjectorOptions{})
	if err != nil {
		t.Fatalf("NewProjector: %v", err)
	}
	for i := range projector.Weights {
		projector.Weights[i] = 0
	}
	controller, err := NewControllerWithConfig(1, 2, ControllerConfig{
		Mode:      ModeMemory,
		Memory:    memory.ADNCOptions(1, 1, 1, 1),
		Projector: projector,
	})
	if err != nil {
		t.Fatalf("NewControllerWithConfig: %v", err)
	}
	if controller.InputCount() != 5 || controller.OutputCount() != 3 {
		t.Fatalf("unexpected dims: inputs=%d outputs=%d", controller.InputCount(), controller.OutputCount())
	}
	current_read_offset := 1 + (1 + 1)
	action1_id := controller.InputCount() + 1 + 1
	genome := linearGenome(controller.InputCount(), controller.OutputCount(), [][3]float64{
		{float64(current_read_offset), float64(action1_id), 10},
	})
	network, err := neat.NewNetwork(genome)
	if err != nil {
		t.Fatalf("NewNetwork: %v", err)
	}
	actions, readouts, _, err := controller.Trace(network, [][]float64{{1}})
	if err != nil {
		t.Fatalf("Trace: %v", err)
	}
	if readouts[0][0] <= 0 {
		t.Fatalf("expected positive readout, got %v", readouts[0])
	}
	if actions[0] != 1 {
		t.Fatalf("action=%d, want 1 from same-tick current readout", actions[0])
	}

}

func TestControllerValidationAndDeterminism(t *testing.T) {

	if _, err := NewControllerWithConfig(1, 1, ControllerConfig{
		Mode:          ModeMemory,
		Memory:        memory.ADNCOptions(2, 1, 1, 1),
		BypassDropout: 1.0,
	}); err == nil {
		t.Fatalf("expected dropout range error")
	}
	wrong, err := memory.NewProjector(1, 2, memory.ProjectorOptions{})
	if err != nil {
		t.Fatalf("NewProjector: %v", err)
	}
	if _, err := NewControllerWithConfig(1, 1, ControllerConfig{
		Mode:      ModeMemory,
		Memory:    memory.ADNCOptions(2, 1, 1, 1),
		Projector: wrong,
	}); err == nil {
		t.Fatalf("expected projector output mismatch")
	}

	controller, err := NewControllerWithConfig(1, 2, ControllerConfig{
		Mode:          ModeMemory,
		Memory:        memory.ADNCOptions(2, 1, 1, 1),
		BypassDropout: 0.5,
		DropoutSeed:   11,
	})
	if err != nil {
		t.Fatalf("NewControllerWithConfig: %v", err)
	}
	genome := linearGenome(controller.InputCount(), controller.OutputCount(), [][3]float64{
		{0, float64(controller.InputCount() + 1 + 1), 0.7},
	})
	network, err := neat.NewNetwork(genome)
	if err != nil {
		t.Fatalf("NewNetwork: %v", err)
	}
	observations := [][]float64{{1}, {0}, {1}}
	actions1, readouts1, state1, err := controller.Trace(network, observations)
	if err != nil {
		t.Fatalf("Trace 1: %v", err)
	}
	actions2, readouts2, state2, err := controller.Trace(network, observations)
	if err != nil {
		t.Fatalf("Trace 2: %v", err)
	}
	for i := range actions1 {

		if actions1[i] != actions2[i] {
			t.Fatalf("action replay diverged at %d", i)
		}
		for j := range readouts1[i] {
			if readouts1[i][j] != readouts2[i][j] {
				t.Fatalf("readout replay diverged at %d", i)
			}
		}

	}
	for i := range state1.Memory {
		if state1.Memory[i] != state2.Memory[i] {
			t.Fatalf("state replay diverged")
		}
	}

}
