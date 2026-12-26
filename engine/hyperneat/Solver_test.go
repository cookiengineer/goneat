package hyperneat

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/neat"
import "encoding/json"
import "math"
import "reflect"
import "testing"

func TestFixedGridIncludesDirectInputOutputLinks(t *testing.T) {

	cppn, err := NewCPPN(evenCPPNGenome(1))
	if err != nil {
		t.Fatalf("NewCPPN: %v", err)
	}
	options := DefaultOptions()
	options.LinkThreshold = 0
	layout := NewGridSubstrateLayout(1, 2, 2, 1)
	solver, err := NewSolver(layout, cppn, options)
	if err != nil {
		t.Fatalf("NewSolver: %v", err)
	}
	// Node ID order is bias, input, hidden, output.
	found := 0
	for _, connection := range solver.Genome().Connections {
		if (connection.In == 1 || connection.In == 2) && connection.Out == 5 {
			found++
		}
	}
	if found != 2 {
		t.Fatalf("direct input-to-output links = %d, want 2", found)
	}

}

func TestLayeredLayoutSolvesWithHiddenToHiddenLinks(t *testing.T) {

	cppn, err := NewCPPN(evenCPPNGenome(1))
	if err != nil {
		t.Fatalf("NewCPPN: %v", err)
	}
	options := DefaultOptions()
	options.LinkThreshold = 0
	layout := NewLayeredSubstrateLayout(2, 1, []int{2, 2})
	solver, err := NewSolver(layout, cppn, options)
	if err != nil {
		t.Fatalf("NewSolver: %v", err)
	}
	if solver.NodeCount() != 8 {
		t.Fatalf("node count = %d, want 8", solver.NodeCount())
	}
	hidden_to_hidden := 0
	for _, connection := range solver.Genome().Connections {
		if connection.In >= 3 && connection.In <= 6 && connection.Out >= 3 && connection.Out <= 6 {
			hidden_to_hidden++
		}
	}
	if hidden_to_hidden == 0 {
		t.Fatal("layered substrate has no hidden-to-hidden links")
	}
	outputs := make([]float64, solver.OutputCount())
	if err := solver.Activate([]float64{0.5, -0.5}, outputs); err != nil {
		t.Fatalf("Activate: %v", err)
	}

}

func linear2DCPPNGenome() *neat.Genome {
	return &neat.Genome{
		ID: 1,
		Nodes: []neat.NodeGene{
			{ID: 0, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 1, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 2, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 3, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 4, Type: neat.NodeBias, Activation: neat.ActivationLinear},
			{ID: 5, Type: neat.NodeOutput, Activation: neat.ActivationLinear},
		},
		Connections: []neat.ConnectionGene{
			{Innovation: 1, In: 4, Out: 5, Weight: 0.5, Enabled: true},
			{Innovation: 2, In: 0, Out: 5, Weight: 1, Enabled: true},
			{Innovation: 3, In: 2, Out: 5, Weight: 1, Enabled: true},
		},
	}
}

func TestCPPNSupports2DCoordinates(t *testing.T) {

	cppn, err := NewCPPN(linear2DCPPNGenome())
	if err != nil {
		t.Fatalf("NewCPPN: %v", err)
	}
	if cppn.InputCount() != CPPNInputs2D {
		t.Fatalf("input count = %d, want 4", cppn.InputCount())
	}
	outputs, err := cppn.Query(Point{X: 1, Y: 2}, Point{X: 3, Y: 4})
	if err != nil {
		t.Fatalf("Query: %v", err)
	}
	if math.Abs(outputs[0]-4.5) > 1e-9 {
		t.Fatalf("2D cppn output = %v, want 4.5", outputs[0])
	}
	options := DefaultOptions()
	options.LinkThreshold = 0
	layout := NewGridSubstrateLayout(1, 2, 1, 1)
	solver, err := NewSolver(layout, cppn, options)
	if err != nil {
		t.Fatalf("NewSolver: %v", err)
	}
	if solver.LinkCount() == 0 {
		t.Fatal("2D CPPN produced no substrate links")
	}

}

func leoCPPNGenome() *neat.Genome {

	nodes := []neat.NodeGene{}
	for i := 0; i < 6; i++ {
		nodes = append(nodes, neat.NodeGene{ID: i, Type: neat.NodeInput, Activation: neat.ActivationLinear})
	}
	nodes = append(nodes,
		neat.NodeGene{ID: 6, Type: neat.NodeBias, Activation: neat.ActivationLinear},
		neat.NodeGene{ID: 7, Type: neat.NodeOutput, Activation: neat.ActivationLinear},
		neat.NodeGene{ID: 8, Type: neat.NodeOutput, Activation: neat.ActivationLinear},
	)
	connections := []neat.ConnectionGene{
		{Innovation: 1, In: 6, Out: 8, Weight: 2, Enabled: true},
		{Innovation: 2, In: 6, Out: 7, Weight: 0.2, Enabled: true},
		{Innovation: 3, In: 0, Out: 7, Weight: 0.5, Enabled: true},
		{Innovation: 4, In: 3, Out: 7, Weight: 0.3, Enabled: true},
	}
	return &neat.Genome{ID: 2, Nodes: nodes, Connections: connections}

}

func leoDatasetLoss(t *testing.T, cppn *CPPN, options Options, layout SubstrateLayout, inputs, targets []float64) float64 {

	t.Helper()
	solver, err := NewSolver(layout, cppn, options)
	if err != nil {
		t.Fatalf("NewSolver: %v", err)
	}
	outputs := make([]float64, solver.OutputCount())
	if err := solver.Activate(inputs, outputs); err != nil {
		t.Fatalf("Activate: %v", err)
	}
	loss, err := backprop.MSELoss{}.Compute(outputs, targets, nil)
	if err != nil {
		t.Fatalf("loss: %v", err)
	}
	return loss

}

func TestCPPNTrainerLEOGradientDirection(t *testing.T) {

	cppn, err := NewCPPN(leoCPPNGenome())
	if err != nil {
		t.Fatalf("NewCPPN: %v", err)
	}
	options := DefaultOptions()
	options.UseLEO = true
	options.WeightRange = 1.0
	options.HiddenActivation = neat.ActivationLinear
	options.OutputActivation = neat.ActivationLinear
	layout := NewGridSubstrateLayout(1, 2, 0, 1)
	trainer, err := NewCPPNTrainer(cppn, layout, options, backprop.NewTrainer(backprop.NewSGD(0, 0), 0), backprop.MSELoss{})
	if err != nil {
		t.Fatalf("NewCPPNTrainer: %v", err)
	}
	inputs := []float64{-1, 1}
	targets := []float64{0.5}
	if _, err := trainer.Learn(inputs, targets, 1); err != nil {
		t.Fatalf("Learn: %v", err)
	}
	gradients := trainer.cppnGraph.WeightGradients()
	const epsilon = 1e-5
	for _, connection := range cppn.Genome().Connections {

		gradient := gradients[connection.Innovation]
		index := cppn.Genome().ConnectionIndex(connection.Innovation)
		original := cppn.Genome().Connections[index].Weight
		cppn.Genome().Connections[index].Weight = original + epsilon
		high := leoDatasetLoss(t, cppn, options, layout, inputs, targets)
		cppn.Genome().Connections[index].Weight = original - epsilon
		low := leoDatasetLoss(t, cppn, options, layout, inputs, targets)
		cppn.Genome().Connections[index].Weight = original
		numeric := (high - low) / (2 * epsilon)
		if math.Abs(gradient-numeric) > 1e-4 {
			t.Fatalf("LEO gradient mismatch for innovation %d: analytic %v numeric %v", connection.Innovation, gradient, numeric)
		}

	}

}

func TestCPPNTrainerEmptyLinkStepIsNoOp(t *testing.T) {

	genome := &neat.Genome{
		Nodes: []neat.NodeGene{
			{ID: 0, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 1, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 2, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 3, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 4, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 5, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 6, Type: neat.NodeBias, Activation: neat.ActivationLinear},
			{ID: 7, Type: neat.NodeOutput, Activation: neat.ActivationLinear},
		},
		Connections: []neat.ConnectionGene{
			{Innovation: 1, In: 0, Out: 7, Weight: 0, Enabled: true},
		},
	}
	cppn, err := NewCPPN(genome)
	if err != nil {
		t.Fatalf("NewCPPN: %v", err)
	}
	options := DefaultOptions()
	options.LinkThreshold = 1.0
	layout := NewGridSubstrateLayout(1, 2, 0, 1)
	trainer, err := NewCPPNTrainer(cppn, layout, options, backprop.NewTrainer(backprop.NewSGD(0.1, 0), 1), backprop.MSELoss{})
	if err != nil {
		t.Fatalf("NewCPPNTrainer: %v", err)
	}
	if _, err := trainer.Learn([]float64{0.5, -0.5}, []float64{1}, 2); err != nil {
		t.Fatalf("empty link step returned error: %v", err)
	}
	if genome.Connections[0].Weight != 0 {
		t.Fatalf("empty link step modified weights: %v", genome.Connections[0].Weight)
	}

}

func TestESQuadtreeRespectsDepthAndBounds(t *testing.T) {

	options := DefaultESOptions()
	options.Width = 4
	options.Height = 2
	options.InitialDepth = 0
	options.MaximalDepth = 1
	options.DivisionThreshold = -1
	options.VarianceThreshold = 1e9
	options.BandingThreshold = 1e9
	points, err := discoverQuadtreePoints(func(x, y float64) (float64, error) {
		return x, nil
	}, options)
	if err != nil {
		t.Fatalf("discoverQuadtreePoints: %v", err)
	}
	if len(points) != 4 {
		t.Fatalf("points = %d, want 4 at maximal depth 1", len(points))
	}
	for _, point := range points {
		if math.Abs(point.X) > 1.000001 || math.Abs(point.Y) > 0.500001 {
			t.Fatalf("point %+v exceeds width/height bounds or max depth", point)
		}
	}

}

func GaussianCPPNGenome() *neat.Genome {
	return &neat.Genome{
		ID: 3,
		Nodes: []neat.NodeGene{
			{ID: 0, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 1, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 2, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 3, Type: neat.NodeInput, Activation: neat.ActivationLinear},
			{ID: 4, Type: neat.NodeBias, Activation: neat.ActivationLinear},
			{ID: 5, Type: neat.NodeHidden, Activation: neat.ActivationGaussian},
			{ID: 6, Type: neat.NodeOutput, Activation: neat.ActivationLinear},
		},
		Connections: []neat.ConnectionGene{
			{Innovation: 1, In: 0, Out: 5, Weight: 1, Enabled: true},
			{Innovation: 2, In: 2, Out: 5, Weight: 1, Enabled: true},
			{Innovation: 3, In: 5, Out: 6, Weight: 1, Enabled: true},
		},
	}
}

func TestESDiscoveryDependsOnSourceCoordinate(t *testing.T) {

	cppn, err := NewCPPN(GaussianCPPNGenome())
	if err != nil {
		t.Fatalf("NewCPPN: %v", err)
	}
	options := DefaultESOptions()
	options.InitialDepth = 1
	options.MaximalDepth = 2
	options.DivisionThreshold = 0.01
	options.VarianceThreshold = 0.01
	options.BandingThreshold = 1
	left, err := discoverQuadtreePoints(cppnScalarQuery(cppn, Point{X: -1}), options)
	if err != nil {
		t.Fatalf("left discovery: %v", err)
	}
	right, err := discoverQuadtreePoints(cppnScalarQuery(cppn, Point{X: 1}), options)
	if err != nil {
		t.Fatalf("right discovery: %v", err)
	}
	if len(left) == 0 || len(right) == 0 {
		t.Fatal("synthetic CPPN discovered no points")
	}
	if reflect.DeepEqual(left, right) == true {
		t.Fatalf("source coordinate had no effect on quadtree discovery")
	}

}

func TestDiscoverESSubstrateIsSparseAndDeterministic(t *testing.T) {

	cppn, err := NewCPPN(evenCPPNGenome(1))
	if err != nil {
		t.Fatalf("NewCPPN: %v", err)
	}
	layout := NewGridSubstrateLayout(1, 2, 0, 1)
	options := DefaultESOptions()
	options.MaximalDepth = 3
	options.IterationLevel = 1
	first, err := DiscoverESSubstrate(cppn, layout, options)
	if err != nil {
		t.Fatalf("DiscoverESSubstrate: %v", err)
	}
	second, err := DiscoverESSubstrate(cppn, layout, options)
	if err != nil {
		t.Fatalf("DiscoverESSubstrate second: %v", err)
	}
	left_json, _ := json.Marshal(first)
	right_json, _ := json.Marshal(second)
	if string(left_json) != string(right_json) {
		t.Fatal("ES discovery is not deterministic")
	}
	if len(first.HiddenPoints) == 0 || len(first.Edges) == 0 {
		t.Fatalf("ES discovery produced %d points and %d edges", len(first.HiddenPoints), len(first.Edges))
	}
	// Verify hidden-hidden edges respect feed-forward Y ordering.
	for _, edge := range first.Edges {
		if edge.SourceType == NodeHidden && edge.TargetType == NodeHidden {

			source := first.HiddenPoints[edge.SourceIndex]
			target := first.HiddenPoints[edge.TargetIndex]
			if target.Y <= source.Y+1e-9 {
				t.Fatalf("hidden-hidden edge is not feed-forward: %+v -> %+v", source, target)
			}

		}
	}

}

func TestBuildESSolverActivates(t *testing.T) {

	cppn, err := NewCPPN(evenCPPNGenome(1))
	if err != nil {
		t.Fatalf("NewCPPN: %v", err)
	}
	base := NewGridSubstrateLayout(1, 2, 0, 1)
	es_options := DefaultESOptions()
	es_options.MaximalDepth = 3
	solver_options := DefaultOptions()
	solver_options.LinkThreshold = 0
	_, solver, err := BuildESSolver(base, cppn, es_options, solver_options)
	if err != nil {
		t.Fatalf("BuildESSolver: %v", err)
	}
	outputs := make([]float64, solver.OutputCount())
	if err := solver.Activate([]float64{0.5, -0.5}, outputs); err != nil {
		t.Fatalf("Activate: %v", err)
	}

}
