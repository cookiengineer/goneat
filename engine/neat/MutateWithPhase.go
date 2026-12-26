package neat

import "github.com/cookiengineer/goneat/engine/random"

// MutateWithPhase applies mutations appropriate to the active search phase.
//
//   - PhaseDefault and PhaseHybrid complexify (add links/nodes/toggle).
//   - PhasePrune simplifies (remove links/nodes).
//   - PhaseBackprop only perturbs weights; training happens separately.
func MutateWithPhase(genome *Genome, tracker *InnovationTracker, options Options, rng *random.Rand, phase Phase) {

	MutateWeights(genome, options, rng)

	switch phase {

	case PhasePrune:
		if rng.Float64() < options.PruneLinkRate {
			PruneLink(genome, rng)
		}
		if rng.Float64() < options.PruneNodeRate {
			PruneNode(genome, rng)
		}

	case PhaseBackprop:
		// NOTE: Weight-only exploitation; gradient training is applied by the
		// population after reproduction.

	default:
		if rng.Float64() < options.AddLinkRate {
			AddLink(genome, tracker, options, rng)
		}
		if rng.Float64() < options.AddNodeRate {
			AddNode(genome, tracker, options, rng)
		}
		if rng.Float64() < options.ToggleEnableRate {
			ToggleEnable(genome, rng)
		}

	}

	// NOTE: Toggling a connection back on could reintroduce a cycle.
	BreakCycles(genome)

}
