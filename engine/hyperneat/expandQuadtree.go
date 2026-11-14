package hyperneat

func expandQuadtree(node *quadNode, depth int, options ESEvolvableOptions, cppn *CPPN) error {

	node.subdivide()
	if err := evaluateChildren(node, cppn); err == nil {

		if depth < options.InitialDepth {
			return expandChildren(node, depth, options, cppn)
		} else if variance(node.child) >= options.DivisionThreshold && depth < options.MaximalDepth {
			return expandChildren(node, depth, options, cppn)
		}
		return nil

	} else {
		return err
	}

}
