package neat

import "github.com/cookiengineer/goneat/engine/random"

// Mutate applies weight mutation plus the configured structural mutations
// using the default (complexifying) phase.
func Mutate(genome *Genome, tracker *InnovationTracker, options Options, rng *random.Rand) {
	MutateWithPhase(genome, tracker, options, rng, PhaseDefault)
}
