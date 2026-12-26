package neat

// NodeType classifies a node in a genome.
type NodeType uint8

const (
	// NodeInput receives data from the outside world.
	NodeInput NodeType = iota
	// NodeBias always evaluates to 1 and provides a trainable offset.
	NodeBias
	// NodeHidden is an evolved internal node.
	NodeHidden
	// NodeOutput produces a control value for the outside world.
	NodeOutput
)

// String returns a human-readable node type name.
func (t NodeType) String() string {
	switch t {

	case NodeInput:
		return "input"

	case NodeBias:
		return "bias"

	case NodeHidden:
		return "hidden"

	case NodeOutput:
		return "output"

	default:
		return "unknown"

	}
}

// MarshalText implements encoding.TextMarshaler.
func (t NodeType) MarshalText() ([]byte, error) {
	return []byte(t.String()), nil
}

// UnmarshalText implements encoding.TextUnmarshaler.
func (t *NodeType) UnmarshalText(text []byte) error {

	switch string(text) {

	case "input":
		*t = NodeInput

	case "bias":
		*t = NodeBias

	case "hidden":
		*t = NodeHidden

	case "output":
		*t = NodeOutput

	default:
		return &UnknownNodeTypeError{Name: string(text)}

	}
	return nil

}
