package neat

// Phase identifies a search mode used by Phased Searching.
//
// Phased Searching (Gauci & Stanley) normally alternates between a
// complexifying phase that adds structure and a simplifying phase that removes
// it. goneat generalises this into four modes so gradient training can
// participate:
//
//   - PhaseDefault   complexify: add links and nodes (standard NEAT mutation)
//   - PhasePrune     simplify: remove links and nodes
//   - PhaseBackprop  exploit: gradient-train weights, no structural change
//   - PhaseHybrid    complexify and gradient-train (explore + exploit)
type Phase uint8

const (
	PhaseDefault Phase = iota
	PhasePrune
	PhaseBackprop
	PhaseHybrid
)

// String returns a human-readable phase name.
func (p Phase) String() string {
	switch p {

	case PhaseDefault:
		return "default"

	case PhasePrune:
		return "prune"

	case PhaseBackprop:
		return "backprop"

	case PhaseHybrid:
		return "hybrid"

	default:
		return "unknown"

	}
}

// Trainable reports whether the phase applies gradient training.
func (p Phase) Trainable() bool {
	return p == PhaseBackprop || p == PhaseHybrid
}
