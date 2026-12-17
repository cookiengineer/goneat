package neat

import "math"

func newSpecies(id int, representative *Genome) *Species {
	return &Species{
		ID:             id,
		Representative: representative,
		BestFitness:    math.Inf(-1),
	}
}
