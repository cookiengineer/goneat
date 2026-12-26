package memorybabi

type cellChange struct {
	Slot   int     `json:"slot"`
	Dim    int     `json:"dim"`
	Before float64 `json:"before"`
	After  float64 `json:"after"`
	Delta  float64 `json:"delta"`
}
