package hyperneat

func evaluateChildren(node *quadNode, cppn *CPPN) error {

	for _, child := range node.child {
		if err := child.evaluate(cppn); err == nil {
			continue
		} else {
			return err
		}
	}
	return nil

}
