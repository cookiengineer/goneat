package adapter

// Entry describes one adapter within a flattened frame.
type Entry struct {
	Name         string    `json:"name"`
	Kind         EntryKind `json:"kind"`
	Offset       int       `json:"offset"`
	Dimensions   int       `json:"dimensions"`
	Placement    Point     `json:"placement"`
	HasPlacement bool      `json:"has_placement"`
}
