package neat

// NodeGene describes a node in a genome.
type NodeGene struct {
	ID         int            `json:"id"`
	Type       NodeType       `json:"type"`
	Activation ActivationType `json:"activation"`
}
