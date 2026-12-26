package pointclassifier

// SessionStats summarizes the currently displayed champion.
type SessionStats struct {
	Fitness      float64 `json:"fitness"`
	Loss         float64 `json:"loss"`
	Accuracy     float64 `json:"accuracy"`
	TestAccuracy float64 `json:"test_accuracy"`
	HasTest      bool    `json:"has_test"`
	Nodes        int     `json:"nodes"`
	Connections  int     `json:"connections"`
}
