package memorydemo

// TaskValue is one of the two scalar reward values written for a key.
type TaskValue struct {
	Label string  `json:"label"`
	Value float64 `json:"value"`
	Class int     `json:"class"`
}
