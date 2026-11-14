package neat

// PhaseTrainer refines a genome's weights in place. It is injected into the
// population so that engine/neat does not depend on engine/backprop.
type PhaseTrainer interface {
	Train(genome *Genome, iterations int) error
}
