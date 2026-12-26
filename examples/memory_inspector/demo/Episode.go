package memorydemo

// Episode is one supervised observation sequence for demo training.
type Episode struct {
	Observations [][]float64
	Target       int
	Label        string
}
