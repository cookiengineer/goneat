package neat

// GenerationStats summarizes one completed generation.
type GenerationStats struct {
	Generation       int     `json:"generation"`
	SpeciesCount     int     `json:"species_count"`
	PopulationSize   int     `json:"population_size"`
	BestFitness      float64 `json:"best_fitness"`
	AverageFitness   float64 `json:"average_fitness"`
	ChampionID       int     `json:"champion_id"`
	TotalEvaluations int     `json:"total_evaluations"`
}
