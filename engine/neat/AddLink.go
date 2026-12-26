package neat

import "github.com/cookiengineer/goneat/engine/random"

// AddLink adds a new connection that does not create a cycle. It returns true
// if a connection was added.
func AddLink(genome *Genome, tracker *InnovationTracker, options Options, rng *random.Rand) bool {

	type candidate struct{ in, out int }
	var candidates []candidate

	for _, source := range genome.Nodes {

		if source.Type == NodeOutput {
			continue
		}
		for _, target := range genome.Nodes {

			if target.Type == NodeInput || target.Type == NodeBias {
				continue
			}
			if source.ID == target.ID || genome.HasConnection(source.ID, target.ID) == true {
				continue
			}
			if reaches(genome, target.ID, source.ID) == true {
				continue
			}
			candidates = append(candidates, candidate{in: source.ID, out: target.ID})

		}

	}

	if len(candidates) > 0 {

		choice := candidates[rng.Intn(len(candidates))]
		genome.Connections = append(genome.Connections, ConnectionGene{
			Innovation: tracker.ConnectionInnovation(choice.in, choice.out),
			In:         choice.in,
			Out:        choice.out,
			Weight:     rng.NormFloat64() * options.InitialWeightStdDev,
			Enabled:    true,
		})
		return true

	} else {
		return false
	}

}
