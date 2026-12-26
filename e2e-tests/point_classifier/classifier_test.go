package main_test

import (
	"encoding/json"
	. "github.com/cookiengineer/goneat/examples/point_classifier/demo"
	"math"
	"testing"
)

func TestPresetsAreDeterministicAndNormalized(t *testing.T) {

	for _, kind := range []string{DatasetCircle, DatasetXOR, DatasetGaussians, DatasetSpiral} {
		first, err := GeneratePreset(kind, 40, 7)
		if err != nil {
			t.Fatalf("%s GeneratePreset: %v", kind, err)
		}
		second, err := GeneratePreset(kind, 40, 7)
		if err != nil {
			t.Fatalf("%s GeneratePreset second: %v", kind, err)
		}
		first_json, _ := json.Marshal(first)
		second_json, _ := json.Marshal(second)
		if string(first_json) != string(second_json) {
			t.Fatalf("%s preset is not deterministic", kind)
		}
		if len(first) != 40 {
			t.Fatalf("%s point count = %d, want 40", kind, len(first))
		}
		ones, zeros := 0, 0
		for _, point := range first {
			if point.X < -1 || point.X > 1 || point.Y < -1 || point.Y > 1 {
				t.Fatalf("%s point outside normalized bounds: %+v", kind, point)
			}
			if math.IsNaN(point.X) || math.IsNaN(point.Y) {
				t.Fatalf("%s point contains NaN: %+v", kind, point)
			}
			if point.Label == 1 {
				ones++
			} else if point.Label == 0 {
				zeros++
			} else {
				t.Fatalf("%s invalid label %v", kind, point.Label)
			}
		}
		if ones == 0 || zeros == 0 {
			t.Fatalf("%s does not contain both classes: %d/%d", kind, ones, zeros)
		}
	}

}

func TestAddPointAndClearPoints(t *testing.T) {

	session, err := NewSession(DefaultConfig())
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	if err := session.ClearPoints(); err != nil {
		t.Fatalf("ClearPoints: %v", err)
	}
	if err := session.AddPoint(2, -2, 1); err != nil {
		t.Fatalf("AddPoint: %v", err)
	}
	if err := session.AddPoint(0, 0, 0); err != nil {
		t.Fatalf("AddPoint second: %v", err)
	}
	if err := session.AddPoint(0, 0, 2); err == nil {
		t.Fatal("AddPoint accepted an invalid label")
	}
	state := session.State()
	if len(state.TrainingPoints) != 2 {
		t.Fatalf("training points = %d, want 2", len(state.TrainingPoints))
	}
	if state.TrainingPoints[0].X != 1 || state.TrainingPoints[0].Y != -1 {
		t.Fatalf("point was not clamped: %+v", state.TrainingPoints[0])
	}
	if state.Dataset != DatasetCustom {
		t.Fatalf("dataset = %q, want custom", state.Dataset)
	}

}

func TestGraphViewIsRenderable(t *testing.T) {

	session, err := NewSession(DefaultConfig())
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	if err := session.SetPreset(DatasetXOR, 80); err != nil {
		t.Fatalf("SetPreset: %v", err)
	}
	for generation := 0; generation < 5; generation++ {
		if err := session.Evolve(); err != nil {
			t.Fatalf("Evolve: %v", err)
		}
	}
	state := session.State()
	if len(state.Graph.Nodes) != state.Stats.Nodes {
		t.Fatalf("graph nodes = %d, stats nodes = %d", len(state.Graph.Nodes), state.Stats.Nodes)
	}
	if state.Graph.NodeCount == 0 || state.Graph.LinkCount == 0 {
		t.Fatalf("empty graph: %+v", state.Graph)
	}
	ids := make(map[int]bool)
	for _, node := range state.Graph.Nodes {
		ids[node.ID] = true
		if node.Type == "" || node.Activation == "" || node.Label == "" {
			t.Fatalf("incomplete node view: %+v", node)
		}
	}
	for _, connection := range state.Graph.Connections {
		if ids[connection.In] != true || ids[connection.Out] != true {
			t.Fatalf("connection references missing node: %+v", connection)
		}
	}
	payload, err := json.Marshal(state)
	if err != nil {
		t.Fatalf("state JSON: %v", err)
	}
	if len(payload) == 0 {
		t.Fatal("empty state JSON")
	}

}

func TestPredictionGridMatchesDimensions(t *testing.T) {

	session, err := NewSession(DefaultConfig())
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	grid, err := session.PredictGrid(16, 12)
	if err != nil {
		t.Fatalf("PredictGrid: %v", err)
	}
	if len(grid) != 16*12 {
		t.Fatalf("grid length = %d, want %d", len(grid), 16*12)
	}
	if _, err := session.PredictGrid(0, 10); err == nil {
		t.Fatal("PredictGrid accepted zero width")
	}

}

func TestBackpropMoreReducesLoss(t *testing.T) {

	config := DefaultConfig()
	config.PopulationSize = 24
	config.BackpropIterations = 0
	session, err := NewSession(config)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	if err := session.SetPreset(DatasetXOR, 100); err != nil {
		t.Fatalf("SetPreset: %v", err)
	}
	before := session.State().Stats.Loss
	for step := 0; step < 6; step++ {
		if err := session.BackpropMore(10); err != nil {
			t.Fatalf("BackpropMore: %v", err)
		}
	}
	after_state := session.State()
	if after_state.Stats.Loss >= before {
		t.Fatalf("loss did not decrease: %.4f -> %.4f", before, after_state.Stats.Loss)
	}

}

func TestSessionLearnXOREndToEnd(t *testing.T) {

	config := DefaultConfig()
	config.PopulationSize = 60
	config.BackpropIterations = 8
	config.Seed = 1
	session, err := NewSession(config)
	if err != nil {
		t.Fatalf("NewSession: %v", err)
	}
	if err := session.SetPreset(DatasetXOR, 160); err != nil {
		t.Fatalf("SetPreset: %v", err)
	}
	initial := session.State().Stats.Accuracy
	for generation := 0; generation < 40; generation++ {
		if err := session.Evolve(); err != nil {
			t.Fatalf("Evolve generation %d: %v", generation, err)
		}
	}
	state := session.State()
	if state.Generation != 40 {
		t.Fatalf("generation = %d, want 40", state.Generation)
	}
	if state.Stats.HasTest != true || len(state.TestPoints) == 0 {
		t.Fatal("preset did not create test points")
	}
	if state.Stats.Accuracy < 0.75 {
		t.Fatalf("final accuracy %.3f too low (initial %.3f)", state.Stats.Accuracy, initial)
	}
	if state.Stats.TestAccuracy < 0.70 {
		t.Fatalf("final test accuracy %.3f too low", state.Stats.TestAccuracy)
	}
	if state.Stats.Accuracy <= initial {
		t.Fatalf("accuracy did not improve: %.3f -> %.3f", initial, state.Stats.Accuracy)
	}

}

func TestResetPopulationIsDeterministic(t *testing.T) {

	config := DefaultConfig()
	config.PopulationSize = 16
	config.BackpropIterations = 2
	first, err := NewSession(config)
	if err != nil {
		t.Fatalf("NewSession first: %v", err)
	}
	second, err := NewSession(config)
	if err != nil {
		t.Fatalf("NewSession second: %v", err)
	}
	for generation := 0; generation < 3; generation++ {
		if err := first.Evolve(); err != nil {
			t.Fatalf("first Evolve: %v", err)
		}
		if err := second.Evolve(); err != nil {
			t.Fatalf("second Evolve: %v", err)
		}
	}
	first_json, _ := json.Marshal(first.State())
	second_json, _ := json.Marshal(second.State())
	if string(first_json) != string(second_json) {
		t.Fatal("identical sessions diverged")
	}

}

func TestConfigValidation(t *testing.T) {

	config := DefaultConfig()
	config.PopulationSize = 1
	if err := config.Validate(); err == nil {
		t.Fatal("invalid population was accepted")
	}
	config = DefaultConfig()
	config.LearningRate = 2
	if err := config.Validate(); err == nil {
		t.Fatal("invalid learning rate was accepted")
	}
	config = DefaultConfig()
	config.AddNodeRate = -0.1
	if err := config.Validate(); err == nil {
		t.Fatal("negative mutation rate was accepted")
	}

}
