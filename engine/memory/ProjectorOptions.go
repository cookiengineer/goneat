package memory

// ProjectorOptions configures the ADNC-style linear signal projection.
type ProjectorOptions struct {
	// Seed initializes the Xavier-uniform weights and defaults to 1 when zero.
	Seed int64
	// LayerNorm enables ADNC's per-tick layer normalization over the signal
	// vector, including learnable scale and beta.
	LayerNorm bool
	// Epsilon is the layer-norm variance epsilon. Zero defaults to 1e-6.
	Epsilon float64
}
