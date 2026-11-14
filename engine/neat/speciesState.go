package neat

type speciesState struct {
	ID               int     `json:"id"`
	RepresentativeID int     `json:"representative_id"`
	MemberIDs        []int   `json:"member_ids"`
	BestFitness      float64 `json:"best_fitness"`
	AverageFitness   float64 `json:"average_fitness"`
	Staleness        int     `json:"staleness"`
}
