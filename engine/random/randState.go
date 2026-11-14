package random

// randState is the serialized form of a Rand.
type randState struct {
	State     uint64  `json:"state"`
	Increment uint64  `json:"increment"`
	Spare     float64 `json:"spare"`
	HasSpare  bool    `json:"has_spare"`
}
