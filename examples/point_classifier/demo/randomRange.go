package pointclassifier

import "github.com/cookiengineer/goneat/engine/random"

func randomRange(rng *random.Rand, minimum, maximum float64) float64 {
	return minimum + rng.Float64()*(maximum-minimum)
}
