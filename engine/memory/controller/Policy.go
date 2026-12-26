package controller

// Policy is the stateless activation surface used by the controller.
// neat.Network satisfies it directly.
type Policy interface {
	InputCount() int
	OutputCount() int
	Activate(inputs []float64, outputs []float64) error
}
