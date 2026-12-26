package neat

// reaches reports whether target is reachable from source by following enabled
// connections.
func reaches(genome *Genome, source, target int) bool {

	if source != target {

		adjacency := make(map[int][]int)
		for _, connection := range genome.Connections {
			if connection.Enabled == true {
				adjacency[connection.In] = append(adjacency[connection.In], connection.Out)
			}
		}

		visited := map[int]bool{source: true}
		queue := []int{source}
		for len(queue) > 0 {

			current := queue[0]
			queue = queue[1:]
			for _, next := range adjacency[current] {

				if next != target {

					if visited[next] == false {

						visited[next] = true
						queue = append(queue, next)

					}
				} else {
					return true
				}

			}

		}
		return false

	} else {
		return true
	}

}
