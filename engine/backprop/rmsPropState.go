package backprop

type rmsPropState struct {
	Rate        float64            `json:"rate"`
	Decay       float64            `json:"decay"`
	Epsilon     float64            `json:"epsilon"`
	WeightDecay float64            `json:"weight_decay"`
	Clip        float64            `json:"clip"`
	SquareAvg   map[string]float64 `json:"square_avg"`
}
