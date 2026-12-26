package memory

// Projection maps a controller latent vector into raw memory signals. Dense
// projectors and generated projections (for example CPPN-backed weights)
// implement the same contract so controllers and trainers can treat them
// interchangeably.
type Projection interface {
	// LatentSize returns the number of controller latent values consumed.
	LatentSize() int
	// SignalSize returns the number of raw memory signals produced.
	SignalSize() int
	// Apply projects latent into signals.
	Apply(latent []float64, signals []float64) error
	// ZeroGradients clears accumulated parameter gradients.
	ZeroGradients()
	// Backward propagates dSignals into parameter gradients and optionally
	// accumulates dLatent.
	Backward(latent []float64, dSignals []float64, dLatent []float64) error
}
