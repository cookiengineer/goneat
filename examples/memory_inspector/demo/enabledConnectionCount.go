package memorydemo

import "github.com/cookiengineer/goneat/engine/neat"

func enabledConnectionCount(genome *neat.Genome) int {

	count := 0
	for _, connection := range genome.Connections {
		if connection.Enabled == true {
			count++
		}
	}
	return count

}
