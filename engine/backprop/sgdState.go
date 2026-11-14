package backprop

type sgdState struct {
	Rate     float64            `json:"rate"`
	Momentum float64            `json:"momentum"`
	Velocity map[string]float64 `json:"velocity"`
}
