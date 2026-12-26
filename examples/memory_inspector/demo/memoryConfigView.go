package memorydemo

type memoryConfigView struct {
	Slots          int     `json:"slots"`
	Width          int     `json:"width"`
	ReadHeads      int     `json:"read_heads"`
	WriteHeads     int     `json:"write_heads"`
	Initialization string  `json:"initialization"`
	MagnitudeFloor float64 `json:"magnitude_floor"`
}
