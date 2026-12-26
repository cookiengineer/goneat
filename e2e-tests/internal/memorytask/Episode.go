package memorytask

// Episode is one scored observation sequence.
type Episode struct {
	Observations [][]float64
	Target       int
	Label        string
}
