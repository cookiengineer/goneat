package main

import "github.com/cookiengineer/goneat/e2e-tests/internal/memorytask"
import "testing"

func TestContextRuleMemorySolves(t *testing.T) {

	_, best, score, err := train(memorytask.ModeMemory, 13, 120, 100, nil)
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	if score < 1.0 {
		t.Fatalf("memory-enabled score %.4f, want 1.0", score)
	}
	if best == nil {
		t.Fatalf("missing best genome")
	}

}

func TestContextRuleMemorylessBounded(t *testing.T) {

	_, _, score, err := train(memorytask.ModeNoMemory, 13, 50, 60, nil)
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	if score > 0.75 {
		t.Fatalf("memoryless controller scored %.4f, theoretical maximum is 0.75", score)
	}

}

func TestContextRuleAblations(t *testing.T) {

	for _, mode := range []memorytask.Mode{memorytask.ModeNoRead, memorytask.ModeNoWrite} {

		_, _, score, err := train(mode, 13, 30, 40, nil)
		if err != nil {
			t.Fatalf("train %s: %v", mode, err)
		}
		if score > 0.75 {
			t.Fatalf("%s scored %.4f, want at most 0.75", mode, score)
		}

	}

}
