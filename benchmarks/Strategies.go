package benchmarks

import "github.com/cookiengineer/goneat/engine/neat"

// Strategies are the four phase modes plus the alternating phased search.
var Strategies = []Strategy{
	{Name: "default", Mode: neat.PhaseDefault},
	{Name: "prune", Mode: neat.PhasePrune},
	{Name: "backprop", Mode: neat.PhaseBackprop},
	{Name: "hybrid", Mode: neat.PhaseHybrid},
	{Name: "phased", Enabled: true, Mode: neat.PhaseDefault},
}
