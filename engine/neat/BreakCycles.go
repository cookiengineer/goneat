package neat

import "sort"

// BreakCycles removes enabled connections until the genome is acyclic. Crossover
// can combine two acyclic parents into a child that contains a cycle; this
// keeps every genome evaluable as a feed-forward network (and differentiable by
// the backprop graph). Only connections that are part of a detected cycle are
// removed, preferring the newest innovation in that cycle. It returns the
// number of connections removed.
func BreakCycles(genome *Genome) int {

	removed := 0
	for {

		index, found := findCycleConnectionIndex(genome)
		if found != true {
			return removed
		}
		genome.Connections = append(genome.Connections[:index], genome.Connections[index+1:]...)
		removed++

	}

}

// findCycleConnectionIndex finds one enabled connection that participates in a
// directed cycle. Among the edges of that cycle, the one with the highest
// innovation number is selected deterministically.
func findCycleConnectionIndex(genome *Genome) (int, bool) {

	adjacency := make(map[int][]int, len(genome.Nodes))
	nodes := make([]int, 0, len(genome.Nodes))
	seen := make(map[int]bool, len(genome.Nodes))
	for _, node := range genome.Nodes {
		if seen[node.ID] != true {
			seen[node.ID] = true
			nodes = append(nodes, node.ID)
		}
	}
	for index, connection := range genome.Connections {
		if connection.Enabled != true {
			continue
		}
		adjacency[connection.In] = append(adjacency[connection.In], index)
		if seen[connection.In] != true {
			seen[connection.In] = true
			nodes = append(nodes, connection.In)
		}
		if seen[connection.Out] != true {
			seen[connection.Out] = true
			nodes = append(nodes, connection.Out)
		}
	}
	sort.Ints(nodes)
	for node_id := range adjacency {
		edges := adjacency[node_id]
		sort.SliceStable(edges, func(i, j int) bool {
			left := genome.Connections[edges[i]]
			right := genome.Connections[edges[j]]
			if left.Innovation != right.Innovation {
				return left.Innovation < right.Innovation
			}
			return edges[i] < edges[j]
		})
		adjacency[node_id] = edges
	}

	color := make(map[int]uint8, len(nodes))
	parent_edge := make(map[int]int, len(nodes))
	var cycle_edge int

	var visit func(int) bool
	visit = func(node_id int) bool {

		color[node_id] = 1
		for _, edge_index := range adjacency[node_id] {

			connection := genome.Connections[edge_index]
			target := connection.Out
			switch color[target] {

			case 0:
				parent_edge[target] = edge_index
				if visit(target) == true {
					return true
				}
			case 1:
				candidates := []int{edge_index}
				current := node_id
				for current != target {
					edge, ok := parent_edge[current]
					if ok != true {
						break
					}
					candidates = append(candidates, edge)
					current = genome.Connections[edge].In
				}
				best := candidates[0]
				for _, candidate := range candidates[1:] {
					best_gene := genome.Connections[best]
					candidate_gene := genome.Connections[candidate]
					if candidate_gene.Innovation > best_gene.Innovation ||
						(candidate_gene.Innovation == best_gene.Innovation && candidate > best) {
						best = candidate
					}
				}
				cycle_edge = best
				return true

			}

		}
		color[node_id] = 2
		return false

	}

	for _, node_id := range nodes {
		if color[node_id] == 0 && visit(node_id) == true {
			return cycle_edge, true
		}
	}
	return 0, false

}
