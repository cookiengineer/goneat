package simulation

// ActivationResult carries an agent's control frame or the error that occurred
// while producing it.
type ActivationResult struct {
	Outputs []float64
	Err     error
}
