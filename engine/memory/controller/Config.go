package controller

import "github.com/cookiengineer/goneat/engine/memory"

// Config controls controller dimensions, memory wiring and dropout.
type Config struct {
	// ObservationCount is the number of external observation values per tick.
	ObservationCount int
	// ActionCount is the number of primary outputs produced by the policy.
	// Remaining policy outputs are latent projection inputs.
	ActionCount int
	// Memory configures the external memory unit.
	Memory memory.Options
	// Projection maps latent outputs to memory signals. Nil creates an
	// identity projector with LayerNorm applied according to LayerNorm.
	Projection memory.Projection
	// LayerNorm applies layer normalization to the default identity projector.
	LayerNorm bool
	// Feedback enables recurrent cell, readout and latent feedback into the
	// policy. Disable it for feed-forward ablations.
	Feedback bool
	// BypassDropout is the probability of dropping a latent value on the
	// bypass/feedback path. Zero disables dropout.
	BypassDropout float64
	// DropoutSeed makes bypass dropout reproducible across runs.
	DropoutSeed int64
}
