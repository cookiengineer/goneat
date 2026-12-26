package hyperneat

// SubstrateConnectivity is an optional interface implemented by layouts that
// define their own sparse or multi-layer connection pattern. Layouts without
// it use the canonical fully connected feed-forward pattern.
type SubstrateConnectivity interface {
	Connections() ([]SubstrateEdge, error)
}
