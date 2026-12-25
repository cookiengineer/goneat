package main

import "testing"

func TestHybridMemoryRuns(t *testing.T) {

	population, best, score, err := train(5, defaultGen, defaultPop, defaultInner, nil)
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	if best == nil || population == nil {
		t.Fatalf("missing trained population/genome")
	}
	if score < 0.75 {
		t.Fatalf("hybrid score %.4f, want at least 0.75", score)
	}

}
