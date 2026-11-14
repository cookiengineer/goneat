package backprop

// Loss computes a scalar loss and its derivative with respect to the network
// outputs. The gradient slice is overwritten in place.
type Loss interface {
	Compute(outputs, targets []float64, gradient []float64) (loss float64, err error)
}
