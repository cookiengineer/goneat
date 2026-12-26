package pointclassifier

// SessionState is the complete JSON state consumed by the browser frontend.
type SessionState struct {
	Config         Config       `json:"config"`
	Dataset        string       `json:"dataset"`
	Generation     int          `json:"generation"`
	Species        int          `json:"species"`
	Stats          SessionStats `json:"stats"`
	TrainingPoints []Point      `json:"training_points"`
	TestPoints     []Point      `json:"test_points"`
	Graph          GraphView    `json:"graph"`
}
