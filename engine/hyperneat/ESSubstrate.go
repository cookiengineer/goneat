package hyperneat

// ESSubstrate is the result of ES-HyperNEAT quadtree discovery. Edge indices
// refer to the layout-local node ordering (bias, input, hidden, output).
type ESSubstrate struct {
	HiddenPoints []Point
	Edges        []SubstrateEdge
}
