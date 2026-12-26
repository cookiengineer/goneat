package hyperneat

type esQuadNode struct {
	x, y          float64
	width, height float64
}

func (n *esQuadNode) children() [4]esQuadNode {

	half_width := n.width / 2
	half_height := n.height / 2
	quarter_width := n.width / 4
	quarter_height := n.height / 4
	return [4]esQuadNode{
		{x: n.x - quarter_width, y: n.y - quarter_height, width: half_width, height: half_height},
		{x: n.x + quarter_width, y: n.y - quarter_height, width: half_width, height: half_height},
		{x: n.x - quarter_width, y: n.y + quarter_height, width: half_width, height: half_height},
		{x: n.x + quarter_width, y: n.y + quarter_height, width: half_width, height: half_height},
	}

}
