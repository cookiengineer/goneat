package hyperneat

import "errors"

// GridSubstrateLayout places inputs along the bottom edge (y = -1) and outputs
// along the top edge (y = +1), evenly spaced on x. The bias sits at the
// origin. This is the canonical HyperNEAT layout.
type GridSubstrateLayout struct {
	biasCount   int
	inputCount  int
	hiddenCount int
	outputCount int
}

// NewGridSubstrateLayout creates a grid layout.
func NewGridSubstrateLayout(bias_count, input_count, hidden_count, output_count int) *GridSubstrateLayout {
	return &GridSubstrateLayout{
		biasCount:   bias_count,
		inputCount:  input_count,
		hiddenCount: hidden_count,
		outputCount: output_count,
	}
}

// NodePosition implements SubstrateLayout.
func (g *GridSubstrateLayout) NodePosition(index int, node_type NodeType) (Point, error) {

	if index >= 0 {

		switch node_type {

		case NodeBias:
			if index < g.biasCount {
				return Point{X: 0, Y: 0, Z: 0}, nil
			} else {
				return Point{}, errors.New("GridSubstrateLayout.NodePosition: bias index out of range")
			}

		case NodeInput:
			if index < g.inputCount {
				return Point{X: spread(index, g.inputCount), Y: -1, Z: 0}, nil
			} else {
				return Point{}, errors.New("GridSubstrateLayout.NodePosition: input index out of range")
			}

		case NodeHidden:
			if index < g.hiddenCount {
				return Point{X: spread(index, g.hiddenCount), Y: 0, Z: 0}, nil
			} else {
				return Point{}, errors.New("GridSubstrateLayout.NodePosition: hidden index out of range")
			}

		case NodeOutput:
			if index < g.outputCount {
				return Point{X: spread(index, g.outputCount), Y: 1, Z: 0}, nil
			} else {
				return Point{}, errors.New("GridSubstrateLayout.NodePosition: output index out of range")
			}

		default:
			return Point{}, errors.New("GridSubstrateLayout.NodePosition: unknown node type")

		}
	} else {
		return Point{}, errors.New("GridSubstrateLayout.NodePosition: negative node index")
	}

}

// BiasCount implements SubstrateLayout.
func (g *GridSubstrateLayout) BiasCount() int { return g.biasCount }

// InputCount implements SubstrateLayout.
func (g *GridSubstrateLayout) InputCount() int { return g.inputCount }

// HiddenCount implements SubstrateLayout.
func (g *GridSubstrateLayout) HiddenCount() int { return g.hiddenCount }

// OutputCount implements SubstrateLayout.
func (g *GridSubstrateLayout) OutputCount() int { return g.outputCount }
