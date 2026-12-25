package main

import "testing"

func TestAssociativeRecallRuns(t *testing.T) {

	_, _, before, after, accuracy, err := train(defaultSeed, defaultEpochs)
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	if before < 0 || after < 0 {
		t.Fatalf("unexpected loss: before=%v after=%v", before, after)
	}
	if accuracy < 0.75 {
		t.Fatalf("accuracy %.4f, want at least 0.75", accuracy)
	}

}
