package hyperneat

func variance(nodes []*quadNode) float64 {

	if len(nodes) < 2 {
		return 0
	}
	mean := 0.0
	for _, node := range nodes {
		mean += node.weight
	}
	mean /= float64(len(nodes))
	accumulator := 0.0
	for _, node := range nodes {

		difference := node.weight - mean
		accumulator += difference * difference

	}
	return accumulator / float64(len(nodes))

}
