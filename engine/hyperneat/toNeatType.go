package hyperneat

import "github.com/cookiengineer/goneat/engine/neat"

func toNeatType(node_type NodeType) neat.NodeType {
	switch node_type {

	case NodeBias:
		return neat.NodeBias

	case NodeInput:
		return neat.NodeInput

	case NodeOutput:
		return neat.NodeOutput

	default:
		return neat.NodeHidden

	}
}
