package neat

// ConnectionGene describes a weighted, optionally enabled connection. The
// innovation number uniquely identifies the connection across a population
// and is what makes crossover align genes correctly.
type ConnectionGene struct {
	Innovation int     `json:"innovation"`
	In         int     `json:"in"`
	Out        int     `json:"out"`
	Weight     float64 `json:"weight"`
	Enabled    bool    `json:"enabled"`
}
