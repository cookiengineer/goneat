package pointclassifier

// Point is one labeled training/test sample in normalized [-1, 1] space.
type Point struct {
	X     float64 `json:"x"`
	Y     float64 `json:"y"`
	Label float64 `json:"label"`
}
