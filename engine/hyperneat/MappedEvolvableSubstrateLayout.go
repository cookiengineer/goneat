package hyperneat

import "errors"

// MappedEvolvableSubstrateLayout is a substrate whose hidden neurons are
// discovered by ES-HyperNEAT rather than fixed by hand. Inputs and outputs are
// placed on opposite edges; hidden points are added from quadtree discovery.
type MappedEvolvableSubstrateLayout struct {
	inputCount           int
	outputCount          int
	hiddenPoints         []Point
	connections          []SubstrateEdge
	hasCustomConnections bool
}

// NewMappedEvolvableSubstrateLayout creates a layout with no hidden points yet.
func NewMappedEvolvableSubstrateLayout(input_count, output_count int) *MappedEvolvableSubstrateLayout {
	return &MappedEvolvableSubstrateLayout{inputCount: input_count, outputCount: output_count}
}

// AddHiddenPoint registers a discovered hidden neuron.
func (l *MappedEvolvableSubstrateLayout) AddHiddenPoint(point Point) {
	l.hiddenPoints = append(l.hiddenPoints, point)
}

// SetHiddenPoints replaces the discovered hidden neurons.
func (l *MappedEvolvableSubstrateLayout) SetHiddenPoints(points []Point) {
	l.hiddenPoints = append([]Point(nil), points...)
}

// HiddenPoints returns the discovered hidden neurons.
func (l *MappedEvolvableSubstrateLayout) HiddenPoints() []Point {
	return append([]Point(nil), l.hiddenPoints...)
}

// SetConnections installs an explicit sparse ES-HyperNEAT connectivity pattern.
func (l *MappedEvolvableSubstrateLayout) SetConnections(edges []SubstrateEdge) {

	l.connections = append([]SubstrateEdge(nil), edges...)
	l.hasCustomConnections = true

}

// HasCustomConnectivity reports whether explicit connectivity was installed.
func (l *MappedEvolvableSubstrateLayout) HasCustomConnectivity() bool {
	return l.hasCustomConnections
}

// Connections implements SubstrateConnectivity.
func (l *MappedEvolvableSubstrateLayout) Connections() ([]SubstrateEdge, error) {
	return append([]SubstrateEdge(nil), l.connections...), nil
}

// NodePosition implements SubstrateLayout.
func (l *MappedEvolvableSubstrateLayout) NodePosition(index int, node_type NodeType) (Point, error) {

	if index >= 0 {

		switch node_type {

		case NodeBias:
			if index == 0 {
				return Point{X: 0, Y: 0, Z: 0}, nil
			} else {
				return Point{}, errors.New("MappedEvolvableSubstrateLayout.NodePosition: only one bias supported")
			}

		case NodeInput:
			if index < l.inputCount {
				return Point{X: spread(index, l.inputCount), Y: -1, Z: 0}, nil
			} else {
				return Point{}, errors.New("MappedEvolvableSubstrateLayout.NodePosition: input index out of range")
			}

		case NodeHidden:
			if index < len(l.hiddenPoints) {
				return l.hiddenPoints[index], nil
			} else {
				return Point{}, errors.New("MappedEvolvableSubstrateLayout.NodePosition: hidden index out of range")
			}

		case NodeOutput:
			if index < l.outputCount {
				return Point{X: spread(index, l.outputCount), Y: 1, Z: 0}, nil
			} else {
				return Point{}, errors.New("MappedEvolvableSubstrateLayout.NodePosition: output index out of range")
			}

		default:
			return Point{}, errors.New("MappedEvolvableSubstrateLayout.NodePosition: unknown node type")

		}
	} else {
		return Point{}, errors.New("MappedEvolvableSubstrateLayout.NodePosition: negative node index")
	}

}

// BiasCount implements SubstrateLayout.
func (l *MappedEvolvableSubstrateLayout) BiasCount() int { return 1 }

// InputCount implements SubstrateLayout.
func (l *MappedEvolvableSubstrateLayout) InputCount() int { return l.inputCount }

// HiddenCount implements SubstrateLayout.
func (l *MappedEvolvableSubstrateLayout) HiddenCount() int { return len(l.hiddenPoints) }

// OutputCount implements SubstrateLayout.
func (l *MappedEvolvableSubstrateLayout) OutputCount() int { return l.outputCount }
