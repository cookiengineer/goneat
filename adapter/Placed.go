package adapter

// Placed is implemented by adapters that know where they belong in a
// HyperNEAT substrate. Placement returns a point in [-1, 1]^3 and whether a
// placement was configured.
type Placed interface {
	Placement() (Point, bool)
}
