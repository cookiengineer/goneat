package hyperneat

type quadNode struct {
	x, y   float64
	size   float64
	weight float64
	child  []*quadNode
}

func (n *quadNode) evaluate(cppn *CPPN) error {

	outputs, err := cppn.Query(Point{}, Point{X: n.x, Y: n.y, Z: 0})
	if err == nil {

		if len(outputs) > 0 {
			n.weight = outputs[0]
		}
		return nil

	} else {
		return err
	}

}

func (n *quadNode) subdivide() {

	half := n.size / 2
	quarter := n.size / 4
	n.child = []*quadNode{
		{x: n.x - quarter, y: n.y - quarter, size: half},
		{x: n.x + quarter, y: n.y - quarter, size: half},
		{x: n.x - quarter, y: n.y + quarter, size: half},
		{x: n.x + quarter, y: n.y + quarter, size: half},
	}

}
