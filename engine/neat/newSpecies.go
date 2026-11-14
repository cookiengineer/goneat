package neat

func newSpecies(id int, representative *Genome) *Species {
	return &Species{
		ID:             id,
		Representative: representative,
		BestFitness:    representative.Fitness,
	}
}
