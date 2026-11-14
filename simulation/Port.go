package simulation

// Port wires one agent goroutine to the world goroutine.
type Port struct {
	Inputs  chan []float64
	Outputs chan ActivationResult
	Done    chan struct{}
}
