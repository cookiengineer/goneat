package neat

import "github.com/cookiengineer/goneat/engine/random"

// AddNode splits a random enabled connection into two, inserting a new hidden
// node. The split is keyed by the parent connection innovation so homologous
// structural mutations receive the same hidden node and activation across
// genomes. It returns true if a node was added.
func AddNode(genome *Genome, tracker *InnovationTracker, options Options, rng *random.Rand) bool {

	var enabled []int
	for index := range genome.Connections {

		if genome.Connections[index].Enabled != true {
			continue
		}
		parent_innovation := genome.Connections[index].Innovation
		if node_id, exists := tracker.SplitNode(parent_innovation); exists == true && genome.HasNode(node_id) == true {
			continue
		}
		enabled = append(enabled, index)

	}
	if len(enabled) > 0 {

		connection_index := enabled[rng.Intn(len(enabled))]
		connection := genome.Connections[connection_index]
		genome.Connections[connection_index].Enabled = false

		new_node_id, _ := tracker.SplitConnection(connection.Innovation)
		activation := ActivationSigmoid
		if len(options.ActivationOptions) > 0 {
			activation = options.ActivationOptions[rng.Intn(len(options.ActivationOptions))]
		}
		genome.Nodes = append(genome.Nodes, NodeGene{
			ID:         new_node_id,
			Type:       NodeHidden,
			Activation: activation,
		})

		genome.Connections = append(genome.Connections,
			ConnectionGene{
				Innovation: tracker.ConnectionInnovation(connection.In, new_node_id),
				In:         connection.In,
				Out:        new_node_id,
				Weight:     1.0,
				Enabled:    true,
			},
			ConnectionGene{
				Innovation: tracker.ConnectionInnovation(new_node_id, connection.Out),
				In:         new_node_id,
				Out:        connection.Out,
				Weight:     connection.Weight,
				Enabled:    true,
			},
		)
		return true

	} else {
		return false
	}

}
