package adapter

// Sensor produces a normalized vector describing some part of the controlled
// program. Sense must return exactly Dimensions values in [-1, 1].
type Sensor interface {
	Name() string
	Dimensions() int
	Sense() []float64
}
