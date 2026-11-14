package adapter

// StringAnchor ties a known string to a normalized position on [-1, 1].
type StringAnchor struct {
	Value    string  `json:"value"`
	Position float64 `json:"position"`
}
