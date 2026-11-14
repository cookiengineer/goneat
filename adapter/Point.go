package adapter

// Point is a coordinate in the unit hypercube used by HyperNEAT substrates.
// Components are expected to lie in [-1, 1].
type Point struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
	Z float64 `json:"z"`
}
