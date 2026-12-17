package neat

// phaseState is the serializable dynamic state of a phaseController. The
// schedule itself comes from PhaseOptions; these fields preserve progress
// through that schedule across snapshot/resume.
type phaseState struct {
	Index       int     `json:"index"`
	Elapsed     int     `json:"elapsed"`
	BestFitness float64 `json:"best_fitness"`
	HaveBest    bool    `json:"have_best"`
	Stalls      int     `json:"stalls"`
}
