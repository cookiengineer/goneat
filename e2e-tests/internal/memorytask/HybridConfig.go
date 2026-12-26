package memorytask

// HybridConfig configures evolution with inner-loop sequence BPTT weight
// training. The projector is kept fixed (only gradients flow through it to the
// controller); controller topology is evolved and its weights are refined by
// gradient descent before fitness evaluation.
type HybridConfig struct {
	Generations    int
	PopulationSize int
	Seed           int64
	InnerSteps     int
	NeatRate       float64
	Momentum       float64
	WeightRange    float64
}
