package memorybabi

type answerView struct {
	Person        int       `json:"person"`
	Predicted     int       `json:"predicted"`
	PredictedName string    `json:"predicted_name"`
	Confidence    float64   `json:"confidence"`
	Probabilities []float64 `json:"probabilities"`
	TruthKnown    bool      `json:"truth_known"`
	TruthPlace    int       `json:"truth_place"`
	TruthName     string    `json:"truth_name"`
	Correct       bool      `json:"correct"`
}
