package adapter

// Control consumes a normalized vector and applies it to the controlled
// program. It receives exactly Dimensions values in [-1, 1].
type Control interface {
	Name() string
	Dimensions() int
	Control(values []float64) error
}
