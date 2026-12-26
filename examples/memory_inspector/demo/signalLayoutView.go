package memorydemo

type signalLayoutView struct {
	Count         int `json:"count"`
	WriteKey      int `json:"write_key"`
	WriteStrength int `json:"write_strength"`
	EraseVector   int `json:"erase_vector"`
	WriteVector   int `json:"write_vector"`
	AllocGate     int `json:"alloc_gate"`
	WriteGate     int `json:"write_gate"`
	ReadKeys      int `json:"read_keys"`
	ReadStrengths int `json:"read_strengths"`
	FreeGates     int `json:"free_gates"`
}
