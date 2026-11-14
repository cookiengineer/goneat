package neat

import "github.com/cookiengineer/goneat/engine/random"

// ToggleEnable flips the enabled state of a random connection, returning true
// if a connection changed.
func ToggleEnable(genome *Genome, rng *random.Rand) bool {

	if len(genome.Connections) > 0 {

		index := rng.Intn(len(genome.Connections))
		genome.Connections[index].Enabled = genome.Connections[index].Enabled != true
		return true

	} else {
		return false
	}

}
