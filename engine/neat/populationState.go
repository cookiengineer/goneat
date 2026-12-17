package neat

import "encoding/json"

type populationState struct {
	Format        string          `json:"format"`
	Version       int             `json:"version"`
	Options       Options         `json:"options"`
	Generation    int             `json:"generation"`
	NextGenomeID  int             `json:"next_genome_id"`
	NextSpeciesID int             `json:"next_species_id"`
	Evaluations   int             `json:"evaluations"`
	Tracker       innovationState `json:"tracker"`
	RNG           json.RawMessage `json:"rng"`
	Genomes       []*Genome       `json:"genomes"`
	Species       []speciesState  `json:"species"`
	BestEver      *Genome         `json:"best_ever"`
	Phase         *phaseState     `json:"phase,omitempty"`
}
