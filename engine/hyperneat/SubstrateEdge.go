package hyperneat

// SubstrateEdge identifies a connection between layout-local node indices.
type SubstrateEdge struct {
	SourceType  NodeType
	SourceIndex int
	TargetType  NodeType
	TargetIndex int
}
