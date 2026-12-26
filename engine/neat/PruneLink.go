package neat

import "github.com/cookiengineer/goneat/engine/random"

// PruneLink removes a random enabled connection, returning true if one was
// removed. Removing genes shrinks the genome, which is the simplifying half of
// phased searching.
func PruneLink(genome *Genome, rng *random.Rand) bool {

	enabled := make([]int, 0, len(genome.Connections))
	for index := range genome.Connections {
		if genome.Connections[index].Enabled == true {
			enabled = append(enabled, index)
		}
	}
	if len(enabled) > 0 {

		index := enabled[rng.Intn(len(enabled))]
		genome.Connections = append(genome.Connections[:index], genome.Connections[index+1:]...)
		return true

	} else {
		return false
	}

}
