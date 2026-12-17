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

// SubstrateEdge identifies a connection between layout-local node indices.
type SubstrateEdge struct {
	SourceType  NodeType
	SourceIndex int
	TargetType  NodeType
	TargetIndex int
}

// SubstrateConnectivity is an optional interface implemented by layouts that
// define their own sparse or multi-layer connection pattern. Layouts without
// it use the canonical fully connected feed-forward pattern.
type SubstrateConnectivity interface {
	Connections() ([]SubstrateEdge, error)
}
