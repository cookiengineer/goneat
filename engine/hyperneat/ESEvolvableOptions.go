package hyperneat

// ESEvolvableOptions configures ES-HyperNEAT hidden-node discovery.
type ESEvolvableOptions struct {
	// InitialDepth is the initial quadtree resolution.
	InitialDepth int
	// MaximalDepth bounds subdivision.
	MaximalDepth int
	// DivisionThreshold subdivides a region whose CPPN variance exceeds it.
	DivisionThreshold float64
	// VarianceThreshold accepts a leaf as a hidden neuron when its variance is
	// at or below it.
	VarianceThreshold float64
	// BandingThreshold rejects leaves whose local spread exceeds it, avoiding
	// points on sharp boundaries.
	BandingThreshold float64
	// Width and Height define the sampled hypercube (typically 2.0 to cover
	// [-1, 1]).
	Width  float64
	Height float64
	// IterationLevel is the number of hidden-to-hidden expansion passes used
	// when discovering connectivity in ES-HyperNEAT.
	IterationLevel int
}
