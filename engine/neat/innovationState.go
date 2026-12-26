package neat

// innovationState is the serialized form of an InnovationTracker.
type innovationState struct {
	NextInnovation int               `json:"next_innovation"`
	NextNodeID     int               `json:"next_node_id"`
	Connections    []connectionState `json:"connections"`
	Splits         []splitState      `json:"splits,omitempty"`
}
