package memorytask

import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "testing"

func TestOfflineBidirectionalUsesFutureContext(t *testing.T) {

	projector, err := memory.NewProjector(2, 9, memory.ProjectorOptions{Seed: 3})
	if err != nil {
		t.Fatalf("NewProjector: %v", err)
	}
	controller, err := NewBidirectionalController(BidirectionalConfig{
		ObservationCount:    1,
		ActionCount:         2,
		ForwardLatentCount:  1,
		BackwardLatentCount: 1,
		Memory:              memory.ADNCOptions(2, 1, 1, 5),
		Projector:           projector,
	})
	if err != nil {
		t.Fatalf("NewBidirectionalController: %v", err)
	}
	// Forward action 1 reads the combined latent's backward component.
	forward_genome := linearGenome(controller.ForwardInputCount(), controller.ForwardOutputCount(), [][3]float64{
		{6, float64(controller.ForwardInputCount() + 1 + 1), 10},
	})
	forward, err := neat.NewNetwork(forward_genome)
	if err != nil {
		t.Fatalf("forward network: %v", err)
	}
	// Backward controller accumulates future observations through its feedback.
	backward_genome := linearGenome(controller.BackwardInputCount(), controller.BackwardOutputCount(), [][3]float64{
		{0, float64(controller.BackwardInputCount() + 1), 1},
		{1, float64(controller.BackwardInputCount() + 1), 1},
	})
	backward, err := neat.NewNetwork(backward_genome)
	if err != nil {
		t.Fatalf("backward network: %v", err)
	}
	observations := [][]float64{{0}, {0}, {1}}
	actions1, readouts1, state1, err := controller.Trace(forward, backward, observations)
	if err != nil {
		t.Fatalf("Trace: %v", err)
	}
	if actions1[0] != 1 {
		t.Fatalf("first action=%d, want 1 from future observation context", actions1[0])
	}
	if len(readouts1) != 3 || len(state1.Memory) != 2 {
		t.Fatalf("unexpected trace shapes")
	}
	actions2, _, state2, err := controller.Trace(forward, backward, observations)
	if err != nil {
		t.Fatalf("Trace replay: %v", err)
	}
	for i := range actions1 {
		if actions1[i] != actions2[i] {
			t.Fatalf("action replay diverged at %d", i)
		}
	}
	for i := range state1.Memory {
		if state1.Memory[i] != state2.Memory[i] {
			t.Fatalf("state replay diverged")
		}
	}

}

func TestBidirectionalValidation(t *testing.T) {

	if _, err := NewBidirectionalController(BidirectionalConfig{}); err == nil {
		t.Fatalf("expected validation error")
	}
	projector, err := memory.NewProjector(2, 9, memory.ProjectorOptions{Seed: 1})
	if err != nil {
		t.Fatalf("NewProjector: %v", err)
	}
	if _, err := NewBidirectionalController(BidirectionalConfig{
		ObservationCount:    1,
		ActionCount:         1,
		ForwardLatentCount:  1,
		BackwardLatentCount: 2,
		Memory:              memory.ADNCOptions(2, 1, 1, 1),
		Projector:           projector,
	}); err == nil {
		t.Fatalf("expected projector input mismatch")
	}

}
