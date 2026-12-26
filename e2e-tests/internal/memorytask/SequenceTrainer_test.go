package memorytask

import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/neat"
import "math"
import "testing"

func almostEqual(a, b, tolerance float64) bool {
	return math.Abs(a-b) <= tolerance
}

func denseLinearGenome(inputCount, outputCount int) *neat.Genome {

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
	for j := 0; j < outputCount; j++ {

		out_id := inputCount + 1 + j
		for source := 0; source <= inputCount; source++ {

			weight := 0.35 * math.Sin(float64(j*19+source+1)*0.7)
			genome.Connections = append(genome.Connections, neat.ConnectionGene{
				Innovation: innovation,
				In:         source,
				Out:        out_id,
				Weight:     weight,
				Enabled:    true,
			})
			innovation++

		}

	}
	return genome

}

func trainerFixture(t *testing.T) (*SequenceTrainer, *Controller, *memory.Projector) {

	t.Helper()
	projector, err := memory.NewProjector(2, 9, memory.ProjectorOptions{Seed: 7, LayerNorm: true})
	if err != nil {
		t.Fatalf("NewProjector: %v", err)
	}
	options := memory.ADNCOptions(2, 1, 1, 5)
	options.MagnitudeFloor = 1e-3
	controller, err := NewControllerWithConfig(1, 2, ControllerConfig{
		Mode:      ModeMemory,
		Memory:    options,
		Projector: projector,
	})
	if err != nil {
		t.Fatalf("NewControllerWithConfig: %v", err)
	}
	genome := denseLinearGenome(controller.InputCount(), controller.OutputCount())
	trainer, err := NewSequenceTrainer(controller, genome, nil, nil)
	if err != nil {
		t.Fatalf("NewSequenceTrainer: %v", err)
	}
	return trainer, controller, projector

}

func TestSequenceTrainerGradients(t *testing.T) {

	trainer, _, projector := trainerFixture(t)
	observations := [][]float64{{0.3}, {0.7}}
	targets := []int{-1, 1}
	loss, err := trainer.ComputeGradients(observations, targets)
	if err != nil {
		t.Fatalf("ComputeGradients: %v", err)
	}
	if math.IsNaN(loss) == true || math.IsInf(loss, 0) == true {
		t.Fatalf("invalid loss %v", loss)
	}

	const epsilon = 1e-6
	const tolerance = 8e-5

	for index := range trainer.Genome.Connections {

		connection := &trainer.Genome.Connections[index]
		original := connection.Weight
		connection.Weight = original + epsilon
		high, err := trainer.Loss(observations, targets)
		if err != nil {
			t.Fatalf("high loss: %v", err)
		}
		connection.Weight = original - epsilon
		low, err := trainer.Loss(observations, targets)
		if err != nil {
			t.Fatalf("low loss: %v", err)
		}
		connection.Weight = original
		numeric := (high - low) / (2 * epsilon)
		analytic := trainer.Graph.WeightGradients()[connection.Innovation]
		if almostEqual(analytic, numeric, tolerance) != true {
			t.Fatalf("connection %d (in %d out %d): analytic %v numeric %v", connection.Innovation, connection.In, connection.Out, analytic, numeric)
		}

	}

	checkVector := func(name string, values []float64, gradients []float64) {

		t.Helper()
		for i := range values {

			original := values[i]
			values[i] = original + epsilon
			high, err := trainer.Loss(observations, targets)
			if err != nil {
				t.Fatalf("%s high: %v", name, err)
			}
			values[i] = original - epsilon
			low, err := trainer.Loss(observations, targets)
			if err != nil {
				t.Fatalf("%s low: %v", name, err)
			}
			values[i] = original
			numeric := (high - low) / (2 * epsilon)
			if almostEqual(gradients[i], numeric, tolerance) != true {
				t.Fatalf("projector %s[%d]: analytic %v numeric %v", name, i, gradients[i], numeric)
			}

		}

	}
	checkVector("weights", projector.Weights, projector.WeightGradients())
	checkVector("bias", projector.Bias, projector.BiasGradients())
	checkVector("scale", projector.Scale, projector.ScaleGradients())
	checkVector("beta", projector.Beta, projector.BetaGradients())

}

func TestEvolveHybridRuns(t *testing.T) {

	trainer, controller, _ := trainerFixture(t)
	episodes := []Episode{
		{Observations: [][]float64{{0.3}, {0.7}}, Target: 1, Label: "target1"},
		{Observations: [][]float64{{-0.2}, {0.4}}, Target: 0, Label: "target0"},
	}
	population, history, err := EvolveHybrid(controller, episodes, episodes, AccuracyScore, HybridConfig{
		Generations:    2,
		PopulationSize: 8,
		Seed:           3,
		InnerSteps:     1,
		NeatRate:       0.05,
		WeightRange:    4,
	}, nil)
	if err != nil {
		t.Fatalf("EvolveHybrid: %v", err)
	}
	if len(history) != 2 {
		t.Fatalf("history length %d, want 2", len(history))
	}
	if population.BestGenome() == nil {
		t.Fatalf("missing best genome")
	}
	if math.IsNaN(history[len(history)-1].BestFitness) == true {
		t.Fatalf("invalid best fitness")
	}
	_ = trainer

}

func TestSequenceTrainerReducesLoss(t *testing.T) {

	trainer, controller, _ := trainerFixture(t)
	observations := [][]float64{{0.3}, {0.7}}
	targets := []int{-1, 1}
	tryOptimizer := func() *SequenceTrainer {

		tr, err := NewSequenceTrainer(controller, trainer.Genome, nil, nil)
		if err != nil {
			t.Fatalf("NewSequenceTrainer: %v", err)
		}
		return tr

	}
	tr := tryOptimizer()
	first, err := tr.Loss(observations, targets)
	if err != nil {
		t.Fatalf("first Loss: %v", err)
	}
	for step := 0; step < 30; step++ {
		if _, err := tr.TrainEpisode(observations, targets); err != nil {
			t.Fatalf("TrainEpisode %d: %v", step, err)
		}
	}
	last, err := tr.Loss(observations, targets)
	if err != nil {
		t.Fatalf("last Loss: %v", err)
	}
	if math.IsNaN(last) == true || math.IsInf(last, 0) == true {
		t.Fatalf("invalid final loss %v", last)
	}
	if last >= first {
		t.Fatalf("loss did not decrease: first %v last %v", first, last)
	}

}
