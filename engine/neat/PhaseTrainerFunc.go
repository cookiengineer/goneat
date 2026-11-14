package neat

// PhaseTrainerFunc adapts a function to the PhaseTrainer interface.
type PhaseTrainerFunc func(genome *Genome, iterations int) error

// Train implements PhaseTrainer.
func (f PhaseTrainerFunc) Train(genome *Genome, iterations int) error {
	return f(genome, iterations)
}
