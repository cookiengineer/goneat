package hyperneat

// NodeType classifies a substrate neuron.
type NodeType uint8

const (
	// NodeBias is a constant-one input.
	NodeBias NodeType = iota
	// NodeInput receives the task input.
	NodeInput
	// NodeHidden is an evolved or discovered intermediate neuron.
	NodeHidden
	// NodeOutput produces the task output.
	NodeOutput
)

// String returns a human-readable node type.
func (t NodeType) String() string {
	switch t {

	case NodeBias:
		return "bias"

	case NodeInput:
		return "input"

	case NodeHidden:
		return "hidden"

	case NodeOutput:
		return "output"

	default:
		return "unknown"

	}
}
