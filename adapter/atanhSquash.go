package adapter

import "math"

// atanhSquash maps a normalized value through atanh, clamping away from the
// asymptotes so the result stays finite.
func atanhSquash(value float64) float64 {

	const limit = 0.999999
	squashed := clampUnit(value)
	if squashed > limit {
		squashed = limit
	} else if squashed < -limit {
		squashed = -limit
	}
	return math.Atanh(squashed)

}
