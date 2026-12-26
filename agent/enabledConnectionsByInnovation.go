package agent

import "github.com/cookiengineer/goneat/engine/neat"
import "sort"

func enabledConnectionsByInnovation(genome *neat.Genome) []int {

	indices := make([]int, 0, len(genome.Connections))
	for index, connection := range genome.Connections {
		if connection.Enabled == true {
			indices = append(indices, index)
		}
	}

	sort.Slice(indices, func(a, b int) bool {
		return genome.Connections[indices[a]].Innovation < genome.Connections[indices[b]].Innovation
	})
	return indices

}
