package hyperneat

import "errors"

// LayeredSubstrateLayout places inputs, one or more hidden layers, and outputs
// on horizontal layers. Its connectivity is fully feed-forward across every
// layer pair in increasing layer order, including direct input-to-output and
// hidden-to-hidden links.
type LayeredSubstrateLayout struct {
	inputCount  int
	outputCount int
	hiddenSizes []int
}

// NewLayeredSubstrateLayout creates a feed-forward layered substrate with the
// supplied hidden layer sizes. A nil or empty hiddenSizes creates a direct
// input-to-output substrate.
func NewLayeredSubstrateLayout(input_count, output_count int, hidden_sizes []int) *LayeredSubstrateLayout {

	sizes := make([]int, len(hidden_sizes))
	copy(sizes, hidden_sizes)
	return &LayeredSubstrateLayout{
		inputCount:  input_count,
		outputCount: output_count,
		hiddenSizes: sizes,
	}

}

// BiasCount implements SubstrateLayout.
func (l *LayeredSubstrateLayout) BiasCount() int { return 1 }

// InputCount implements SubstrateLayout.
func (l *LayeredSubstrateLayout) InputCount() int { return l.inputCount }

// HiddenCount implements SubstrateLayout.
func (l *LayeredSubstrateLayout) HiddenCount() int {

	total := 0
	for _, size := range l.hiddenSizes {
		if size > 0 {
			total += size
		}
	}
	return total

}

// OutputCount implements SubstrateLayout.
func (l *LayeredSubstrateLayout) OutputCount() int { return l.outputCount }

// NodePosition implements SubstrateLayout.
func (l *LayeredSubstrateLayout) NodePosition(index int, node_type NodeType) (Point, error) {

	if index >= 0 {

		layers := len(l.hiddenSizes)
		switch node_type {

		case NodeBias:
			if index >= 1 {

				return Point{}, errors.New("LayeredSubstrateLayout.NodePosition: bias index out of range")
			} else {
				return Point{X: 0, Y: 0, Z: 0}, nil
			}

		case NodeInput:
			if index >= l.inputCount {

				return Point{}, errors.New("LayeredSubstrateLayout.NodePosition: input index out of range")
			} else {
				return Point{X: spread(index, l.inputCount), Y: -1, Z: 0}, nil
			}

		case NodeOutput:
			if index >= l.outputCount {

				return Point{}, errors.New("LayeredSubstrateLayout.NodePosition: output index out of range")
			} else {
				return Point{X: spread(index, l.outputCount), Y: 1, Z: 0}, nil
			}

		case NodeHidden:
			if index < l.HiddenCount() {

				offset := 0
				for layer_index, size := range l.hiddenSizes {

					if size < 0 {
						size = 0
					}
					if index >= offset+size {

						offset += size
					} else {

						local := index - offset
						y := -1.0 + 2.0*float64(layer_index+1)/float64(layers+1)
						return Point{X: spread(local, size), Y: y, Z: 0}, nil

					}

				}
				return Point{}, errors.New("LayeredSubstrateLayout.NodePosition: hidden index out of range")

			} else {
				return Point{}, errors.New("LayeredSubstrateLayout.NodePosition: hidden index out of range")
			}

		default:
			return Point{}, errors.New("LayeredSubstrateLayout.NodePosition: unknown node type")

		}

	} else {
		return Point{}, errors.New("LayeredSubstrateLayout.NodePosition: negative node index")
	}

}

// Connections implements SubstrateConnectivity.
func (l *LayeredSubstrateLayout) Connections() ([]SubstrateEdge, error) {

	if l.inputCount >= 0 && l.outputCount >= 0 {

		type layer struct {
			node_type NodeType
			count     int
			offset    int
		}
		layers := make([]layer, 0, len(l.hiddenSizes)+2)
		layers = append(layers, layer{node_type: NodeInput, count: l.inputCount})
		hidden_offset := 0
		for _, size := range l.hiddenSizes {

			if size < 0 {
				size = 0
			}
			if size > 0 {

				layers = append(layers, layer{node_type: NodeHidden, count: size, offset: hidden_offset})
				hidden_offset += size

			}

		}
		layers = append(layers, layer{node_type: NodeOutput, count: l.outputCount})

		var edges []SubstrateEdge
		for _, target := range layers {
			if target.node_type != NodeInput {

				for target_index := 0; target_index < target.count; target_index++ {
					edges = append(edges, SubstrateEdge{
						SourceType:  NodeBias,
						SourceIndex: 0,
						TargetType:  target.node_type,
						TargetIndex: target.offset + target_index,
					})
				}
			} else {
				continue
			}

		}
		for source_layer := 0; source_layer < len(layers); source_layer++ {
			for target_layer := source_layer + 1; target_layer < len(layers); target_layer++ {

				source := layers[source_layer]
				target := layers[target_layer]
				for source_index := 0; source_index < source.count; source_index++ {
					for target_index := 0; target_index < target.count; target_index++ {
						edges = append(edges, SubstrateEdge{
							SourceType:  source.node_type,
							SourceIndex: source.offset + source_index,
							TargetType:  target.node_type,
							TargetIndex: target.offset + target_index,
						})
					}
				}

			}
		}
		return edges, nil

	} else {
		return nil, errors.New("LayeredSubstrateLayout.Connections: invalid dimensions")
	}

}
