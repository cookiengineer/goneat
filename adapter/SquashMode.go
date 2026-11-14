package adapter

// SquashMode selects how a ScalarAdapter maps an unbounded value into [-1, 1].
type SquashMode int

const (
	// ClampMode maps a bounded value linearly and clips outside the bounds.
	ClampMode SquashMode = iota
	// TanhMode maps an unbounded value through tanh(value/scale).
	TanhMode
)
