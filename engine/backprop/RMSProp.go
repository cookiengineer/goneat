package backprop

import "encoding/json"
import "math"
import "strconv"

// RMSProp is an adaptive optimizer with weight decay and gradient clipping,
// mirroring the reference implementation in backprop-neat-js.
type RMSProp struct {
	Rate        float64 `json:"rate"`
	Decay       float64 `json:"decay"`
	Epsilon     float64 `json:"epsilon"`
	WeightDecay float64 `json:"weight_decay"`
	Clip        float64 `json:"clip"`
	squareAvg   map[int]float64
}

// NewRMSProp creates an RMSProp optimizer with sensible defaults for the
// omitted values.
func NewRMSProp(rate, decay, epsilon, weight_decay, clip float64) *RMSProp {

	if decay <= 0 || decay >= 1 {
		decay = 0.9
	}
	if epsilon <= 0 {
		epsilon = 1e-8
	}
	return &RMSProp{
		Rate:        rate,
		Decay:       decay,
		Epsilon:     epsilon,
		WeightDecay: weight_decay,
		Clip:        clip,
		squareAvg:   map[int]float64{},
	}

}

// Kind implements Optimizer.
func (r *RMSProp) Kind() string { return "rmsprop" }

// Update implements Optimizer.
func (r *RMSProp) Update(key int, parameter, gradient float64) float64 {

	if r.Clip > 0 {
		if gradient > r.Clip {
			gradient = r.Clip
		} else if gradient < -r.Clip {
			gradient = -r.Clip
		}
	}
	if r.WeightDecay > 0 {
		gradient += r.WeightDecay * parameter
	}
	average := r.Decay*r.squareAvg[key] + (1-r.Decay)*gradient*gradient
	r.squareAvg[key] = average
	return parameter - r.Rate*gradient/(math.Sqrt(average)+r.Epsilon)

}

// MarshalJSON implements json.Marshaler.
func (r *RMSProp) MarshalJSON() ([]byte, error) {

	square_avg := make(map[string]float64, len(r.squareAvg))
	for key, value := range r.squareAvg {
		square_avg[strconv.Itoa(key)] = value
	}
	return json.Marshal(rmsPropState{
		Rate:        r.Rate,
		Decay:       r.Decay,
		Epsilon:     r.Epsilon,
		WeightDecay: r.WeightDecay,
		Clip:        r.Clip,
		SquareAvg:   square_avg,
	})

}

// UnmarshalJSON implements json.Unmarshaler.
func (r *RMSProp) UnmarshalJSON(data []byte) error {

	var state rmsPropState
	if err := json.Unmarshal(data, &state); err == nil {

		r.Rate = state.Rate
		r.Decay = state.Decay
		r.Epsilon = state.Epsilon
		r.WeightDecay = state.WeightDecay
		r.Clip = state.Clip
		r.squareAvg = make(map[int]float64, len(state.SquareAvg))
		for key, value := range state.SquareAvg {

			v, _ := strconv.Atoi(key)
			r.squareAvg[v] = value

		}
		return nil

	} else {
		return err
	}

}
