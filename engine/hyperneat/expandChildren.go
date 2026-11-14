package hyperneat

func expandChildren(node *quadNode, depth int, options ESEvolvableOptions, cppn *CPPN) error {

	for _, child := range node.child {
		if err := expandQuadtree(child, depth+1, options, cppn); err == nil {
			continue
		} else {
			return err
		}
	}
	return nil

}
