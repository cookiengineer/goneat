package hyperneat

func cleanESSubstrate(hidden_points []Point, edges []SubstrateEdge) ([]Point, []SubstrateEdge) {

	count := len(hidden_points)
	reachable := make([]bool, count)
	can_reach_output := make([]bool, count)
	hidden_out := make([][]int, count)
	hidden_in := make([][]int, count)

	for _, edge := range edges {

		if edge.SourceType == NodeHidden && edge.TargetType == NodeHidden {
			if edge.SourceIndex >= 0 && edge.SourceIndex < count && edge.TargetIndex >= 0 && edge.TargetIndex < count {

				hidden_out[edge.SourceIndex] = append(hidden_out[edge.SourceIndex], edge.TargetIndex)
				hidden_in[edge.TargetIndex] = append(hidden_in[edge.TargetIndex], edge.SourceIndex)

			}
		}
		if edge.TargetType == NodeHidden && edge.SourceType != NodeHidden && edge.TargetIndex < count {
			reachable[edge.TargetIndex] = true
		}
		if edge.SourceType == NodeHidden && edge.TargetType == NodeOutput && edge.SourceIndex < count {
			can_reach_output[edge.SourceIndex] = true
		}

	}

	queue := make([]int, 0, count)
	for index, ok := range reachable {
		if ok == true {
			queue = append(queue, index)
		}
	}
	for len(queue) > 0 {

		current := queue[0]
		queue = queue[1:]
		for _, next := range hidden_out[current] {
			if reachable[next] != true {

				reachable[next] = true
				queue = append(queue, next)

			}
		}

	}

	queue = queue[:0]
	for index, ok := range can_reach_output {
		if ok == true {
			queue = append(queue, index)
		}
	}
	for len(queue) > 0 {

		current := queue[0]
		queue = queue[1:]
		for _, previous := range hidden_in[current] {
			if can_reach_output[previous] != true {

				can_reach_output[previous] = true
				queue = append(queue, previous)

			}
		}

	}

	keep := make([]bool, count)
	for index := range keep {
		keep[index] = reachable[index] && can_reach_output[index]
	}
	remap := make(map[int]int, count)
	clean_points := make([]Point, 0, count)
	for index, point := range hidden_points {
		if keep[index] == true {

			remap[index] = len(clean_points)
			clean_points = append(clean_points, point)

		}
	}
	clean_edges := make([]SubstrateEdge, 0, len(edges))
	for _, edge := range edges {

		if edge.SourceType == NodeHidden {

			next, ok := remap[edge.SourceIndex]
			if ok == true {

				edge.SourceIndex = next
			} else {
				continue
			}

		}
		if edge.TargetType == NodeHidden {

			next, ok := remap[edge.TargetIndex]
			if ok == true {

				edge.TargetIndex = next
			} else {
				continue
			}

		}
		clean_edges = append(clean_edges, edge)

	}
	return clean_points, clean_edges

}
