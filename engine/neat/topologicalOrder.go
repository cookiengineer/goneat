package neat

// topologicalOrder returns node IDs in a valid evaluation order using Kahn's
// algorithm over enabled connections.
func topologicalOrder(genome *Genome) ([]int, error) {

	indegree := make(map[int]int, len(genome.Nodes))
	adjacency := make(map[int][]int, len(genome.Nodes))
	for _, node := range genome.Nodes {
		indegree[node.ID] = 0
	}
	for _, connection := range genome.Connections {

		if connection.Enabled != true {
			continue
		}
		adjacency[connection.In] = append(adjacency[connection.In], connection.Out)
		indegree[connection.Out]++

	}

	queue := make([]int, 0, len(genome.Nodes))
	for _, node := range genome.Nodes {
		if indegree[node.ID] == 0 {
			queue = append(queue, node.ID)
		}
	}

	order := make([]int, 0, len(genome.Nodes))
	for len(queue) > 0 {

		// NOTE: Keep the frontier sorted so evaluation order is deterministic
		// across runs and map iteration order.
		sortInts(queue)
		id := queue[0]
		queue = queue[1:]
		order = append(order, id)

		next := adjacency[id]
		sortInts(next)
		for _, target := range next {

			indegree[target]--
			if indegree[target] == 0 {
				queue = append(queue, target)
			}

		}

	}

	if len(order) == len(genome.Nodes) {
		return order, nil
	} else {
		return nil, ErrCyclicNetwork
	}

}
