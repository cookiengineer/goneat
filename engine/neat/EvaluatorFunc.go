package neat

// EvaluatorFunc adapts a function to the Evaluator interface.
type EvaluatorFunc func(genome *Genome) (float64, error)

// Evaluate implements Evaluator.
func (f EvaluatorFunc) Evaluate(genome *Genome) (float64, error) { return f(genome) }
