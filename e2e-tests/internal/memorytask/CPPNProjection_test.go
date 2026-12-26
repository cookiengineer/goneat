package memorytask

import "github.com/cookiengineer/goneat/engine/hyperneat"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "math"
import "testing"

func testCPPN(seed int64) (*hyperneat.CPPN, error) {

	options := neat.DefaultOptions(hyperneat.CPPNInputs2D, 1)
	options.OutputActivation = neat.ActivationTanh
	options.InitialWeightStdDev = 0.6
	tracker := neat.NewInnovationTracker(hyperneat.CPPNInputs2D, 1)
	return hyperneat.NewCPPN(neat.NewSeededGenome(options, tracker, random.New(seed)))

}

func TestCPPNProjectionGradients(t *testing.T) {

	cppn, err := testCPPN(7)
	if err != nil {
		t.Fatalf("NewCPPN: %v", err)
	}
	projection, err := NewCPPNProjection(cppn, 2, 3, memory.ProjectorOptions{Seed: 3, LayerNorm: true}, 2, nil)
	if err != nil {
		t.Fatalf("NewCPPNProjection: %v", err)
	}
	target := make([]float64, len(projection.Projector.Weights))
	for i := range target {
		target[i] = 0.4 * math.Sin(float64(i)*0.9+0.2)
	}
	loss := func() float64 {

		total := 0.0
		for i := range target {
			total += projection.Projector.Weights[i] * target[i]
		}
		return total

	}
	projection.ZeroGradients()
	if err := projection.AccumulateWeightGradients(target); err != nil {
		t.Fatalf("AccumulateWeightGradients: %v", err)
	}

	const epsilon = 1e-6
	const tolerance = 5e-5
	genome := cppn.Genome()
	for index := range genome.Connections {

		connection := &genome.Connections[index]
		original := connection.Weight
		connection.Weight = original + epsilon
		if err := projection.Refresh(); err != nil {
			t.Fatalf("Refresh high: %v", err)
		}
		high := loss()
		connection.Weight = original - epsilon
		if err := projection.Refresh(); err != nil {
			t.Fatalf("Refresh low: %v", err)
		}
		low := loss()
		connection.Weight = original
		if err := projection.Refresh(); err != nil {
			t.Fatalf("Refresh restore: %v", err)
		}
		numeric := (high - low) / (2 * epsilon)
		analytic := projection.Graph.WeightGradients()[connection.Innovation]
		if almostEqual(analytic, numeric, tolerance) != true {
			t.Fatalf("cppn connection %d: analytic %v numeric %v", connection.Innovation, analytic, numeric)
		}

	}

	signals := make([]float64, 3)
	if err := projection.Projector.Apply([]float64{0.2, -0.4}, signals); err != nil {
		t.Fatalf("Apply: %v", err)
	}

}
