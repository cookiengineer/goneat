package main

import "github.com/cookiengineer/goneat/e2e-tests/internal/memorytask"
import "github.com/cookiengineer/goneat/engine/memory"

type benchmarkTask struct {
	Name        string
	Obs         int
	Actions     int
	Memory      memory.Options
	LatentCount int
	LayerNorm   bool
	Episodes    []memorytask.Episode
}
