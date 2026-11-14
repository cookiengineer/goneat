package backprop

// Optimizer updates a single parameter given its gradient. State is keyed by
// connection innovation so it survives topology changes and snapshots.
type Optimizer interface {
	// Kind identifies the optimizer implementation for serialization.
	Kind() string
	// Update returns the new value of the parameter.
	Update(key int, parameter, gradient float64) float64
}
