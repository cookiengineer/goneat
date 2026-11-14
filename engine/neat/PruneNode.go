package neat

import "github.com/cookiengineer/goneat/engine/random"

// PruneNode removes a random hidden node together with every connection that
// touches it, returning true if one was removed. Input, bias and output nodes
// are never removed.
func PruneNode(genome *Genome, rng *random.Rand) bool {

	hidden := genome.HiddenIDs()
	if len(hidden) > 0 {

		node_id := hidden[rng.Intn(len(hidden))]

		nodes := genome.Nodes[:0]
		for _, node := range genome.Nodes {
			if node.ID != node_id {
				nodes = append(nodes, node)
			}
		}
		genome.Nodes = nodes

		connections := genome.Connections[:0]
		for _, connection := range genome.Connections {
			if connection.In != node_id && connection.Out != node_id {
				connections = append(connections, connection)
			}
		}
		genome.Connections = connections
		return true

	} else {
		return false
	}

}
