package memory

func clamp(value, low, high float64) float64 {
	if value >= low {

		if value <= high {

			return value
		} else

		// contentWeightingBackward differentiates softmax cosine attention. dWeights
		// is the gradient wrt the returned weighting; it accumulates into dMemory,
		// dKey and dStrength. dScores is a scratch slice of length slots.
		{
			return high
		}
	} else {
		return low
	}

}
