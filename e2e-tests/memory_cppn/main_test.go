package main

import "math"
import "testing"

func TestCPPNProjectionTrainingRuns(t *testing.T) {

	_, _, _, before, after, accuracy, err := train(defaultSeed, defaultSteps)
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	if math.IsNaN(before) || math.IsNaN(after) || math.IsNaN(accuracy) {
		t.Fatalf("non-finite result: before=%v after=%v accuracy=%v", before, after, accuracy)
	}
	if after > before+0.5 {
		t.Fatalf("loss diverged: before=%v after=%v", before, after)
	}
	if accuracy < 0.75 {
		t.Fatalf("accuracy %.4f, want at least 0.75", accuracy)
	}

}
