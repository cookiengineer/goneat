package neat

// splitState records the structural node gene created by splitting a
// connection. Keying by parent innovation gives independently evolved genomes
// the same hidden node identity.
type splitState struct {
	ParentInnovation int `json:"parent_innovation"`
	NodeID           int `json:"node_id"`
}
