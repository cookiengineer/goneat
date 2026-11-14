package benchmarks

import "github.com/cookiengineer/goneat/engine/neat"

// Strategy is one search configuration to compare.
type Strategy struct {
	Name string
	// Enabled turns on phased searching with a cycling schedule.
	Enabled bool
	// Mode is the fixed phase used when Enabled is false.
	Mode neat.Phase
	// Schedule overrides the default {default, prune} schedule when Enabled.
	Schedule []neat.Phase
}
