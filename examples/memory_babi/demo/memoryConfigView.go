package memorybabi

type memoryConfigView struct {
	Slots          int     `json:"slots"`
	Width          int     `json:"width"`
	ReadHeads      int     `json:"read_heads"`
	WriteHeads     int     `json:"write_heads"`
	Initialization string  `json:"initialization"`
	MagnitudeFloor float64 `json:"magnitude_floor"`
	LatentCount    int     `json:"latent_count"`
	LayerNorm      bool    `json:"layer_norm"`
}
