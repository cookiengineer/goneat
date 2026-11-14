package agent

// Brain is the minimal interface an Agent needs to act. Brains are
// interchangeable: NEAT-evolved networks, fixed backprop networks and
// HyperNEAT substrates all satisfy it.
type Brain interface {
	// Activate maps inputs onto outputs. Both slices are sized by the caller.
	Activate(inputs, outputs []float64) error
	// Clone returns a deep, independent copy.
	Clone() Brain
	// Encode serializes the brain for snapshots.
	Encode() ([]byte, error)
	// Decode restores a brain from Encode's output.
	Decode(data []byte) error
}
