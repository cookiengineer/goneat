package memorydemo

// TaskKey is one of the two content keys used by the associative recall task.
type TaskKey struct {
	Name string  `json:"name"`
	X    float64 `json:"x"`
	Y    float64 `json:"y"`
}
