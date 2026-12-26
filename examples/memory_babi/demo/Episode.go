package memorybabi

// Episode is one complete training or evaluation story with a question.
type Episode struct {
	Index        int
	Facts        []Fact
	QueryPerson  int
	TargetPlace  int
	Tokens       []int
	Observations [][]float64
	Targets      []int
	Label        string
}
