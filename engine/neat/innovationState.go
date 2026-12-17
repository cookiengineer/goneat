package neat

// innovationState is the serialized form of an InnovationTracker.
type innovationState struct {
	NextInnovation int               `json:"next_innovation"`
	NextNodeID     int               `json:"next_node_id"`
	Connections    []connectionState `json:"connections"`
	Splits         []splitState      `json:"splits,omitempty"`
}

// splitState records the structural node gene created by splitting a
// connection. Keying by parent innovation gives independently evolved genomes
// the same hidden node identity.
type splitState struct {
	ParentInnovation int `json:"parent_innovation"`
	NodeID           int `json:"node_id"`
}
