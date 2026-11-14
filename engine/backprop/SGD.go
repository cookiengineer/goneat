package backprop

import "encoding/json"
import "strconv"

// SGD is stochastic gradient descent with momentum.
type SGD struct {
	Rate     float64 `json:"rate"`
	Momentum float64 `json:"momentum"`
	velocity map[int]float64
}

// NewSGD creates an SGD optimizer. A momentum of 0 disables it.
func NewSGD(rate, momentum float64) *SGD {
	return &SGD{Rate: rate, Momentum: momentum, velocity: map[int]float64{}}
}

// Kind implements Optimizer.
func (s *SGD) Kind() string { return "sgd" }

// Update implements Optimizer.
func (s *SGD) Update(key int, parameter, gradient float64) float64 {

	velocity := s.Momentum*s.velocity[key] - s.Rate*gradient
	s.velocity[key] = velocity
	return parameter + velocity

}

// MarshalJSON implements json.Marshaler.
func (s *SGD) MarshalJSON() ([]byte, error) {

	velocity := make(map[string]float64, len(s.velocity))
	for key, value := range s.velocity {
		velocity[strconv.Itoa(key)] = value
	}
	return json.Marshal(sgdState{Rate: s.Rate, Momentum: s.Momentum, Velocity: velocity})

}

// UnmarshalJSON implements json.Unmarshaler.
func (s *SGD) UnmarshalJSON(data []byte) error {

	var state sgdState
	if err := json.Unmarshal(data, &state); err == nil {

		s.Rate = state.Rate
		s.Momentum = state.Momentum
		s.velocity = make(map[int]float64, len(state.Velocity))
		for key, value := range state.Velocity {

			v, _ := strconv.Atoi(key)
			s.velocity[v] = value

		}
		return nil

	} else {
		return err
	}

}
