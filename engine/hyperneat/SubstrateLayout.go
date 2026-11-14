package hyperneat

// SubstrateLayout places neurons in the unit hypercube. Implementations define
// the geometry that gives HyperNEAT its generalization properties.
type SubstrateLayout interface {
	// NodePosition returns the coordinate of the index-th neuron of a type.
	NodePosition(index int, node_type NodeType) (Point, error)
	BiasCount() int
	InputCount() int
	HiddenCount() int
	OutputCount() int
}
