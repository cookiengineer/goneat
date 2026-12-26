package memorytask

import "github.com/cookiengineer/goneat/engine/memory"

// ControllerConfig configures a controller rollout.
type ControllerConfig struct {
	Mode   Mode
	Memory memory.Options
	// Projector maps the controller latent vector to memory control signals.
	// Nil creates an identity projector over the memory signal layout.
	Projector *memory.Projector
	// Projection is the general projection contract (dense or generated).
	// When set it takes precedence over Projector.
	Projection memory.Projection
	// LayerNorm applies ADNC-style normalization to the default identity
	// projector when no explicit Projector is supplied.
	LayerNorm bool
	// BypassDropout is the probability of dropping a controller latent value
	// on the memory bypass path during training. Zero disables dropout.
	BypassDropout float64
	// DropoutSeed makes bypass dropout reproducible.
	DropoutSeed int64
}
