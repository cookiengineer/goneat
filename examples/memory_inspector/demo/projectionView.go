package memorydemo

type projectionView struct {
	InputCount  int         `json:"input_count"`
	OutputCount int         `json:"output_count"`
	Weights     [][]float64 `json:"weights"`
}
