package main

import "testing"

func TestAblationComparisons(t *testing.T) {

	rows, err := runComparisons()
	if err != nil {
		t.Fatalf("runComparisons: %v", err)
	}
	if len(rows) != 8 {
		t.Fatalf("got %d comparison rows, want 8", len(rows))
	}
	scores := map[string]float64{}
	for _, row := range rows {

		if row.Score < 0 || row.Score > 1 {
			t.Fatalf("%s/%s score out of range: %v", row.Task, row.Mode, row.Score)
		}
		scores[row.Task+"/"+row.Mode] = row.Score

	}
	for _, key := range []string{
		"delayed-cue/evolution",
		"delayed-cue/bptt",
		"delayed-cue/hybrid",
		"delayed-cue/cppn",
		"associative-recall/bptt",
		"associative-recall/cppn",
	} {
		if scores[key] < 0.75 {
			t.Fatalf("%s score %.4f, want at least 0.75", key, scores[key])
		}
	}
	if scores["associative-recall/evolution"] < 0.5 || scores["associative-recall/hybrid"] < 0.5 {
		t.Fatalf("unexpected associative evolution/hybrid scores: %v", scores)
	}

}
