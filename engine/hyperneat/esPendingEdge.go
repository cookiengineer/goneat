package hyperneat

type esPendingEdge struct {
	source_type  NodeType
	source_index int
	source_point Point
	target_type  NodeType
	target_index int
	target_point Point
}
