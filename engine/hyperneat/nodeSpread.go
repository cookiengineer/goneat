package hyperneat

func nodeSpread(nodes []*quadNode) float64 {

	if len(nodes) == 0 {
		return 0
	}
	minimum, maximum := nodes[0].weight, nodes[0].weight
	for _, node := range nodes[1:] {

		if node.weight < minimum {
			minimum = node.weight
		}
		if node.weight > maximum {
			maximum = node.weight
		}

	}
	return maximum - minimum

}
