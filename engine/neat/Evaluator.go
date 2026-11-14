package neat

// Evaluator assigns a fitness to a genome. Higher is better.
type Evaluator interface {
	Evaluate(genome *Genome) (float64, error)
}
