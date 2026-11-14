package adapter

// EntryKind distinguishes sensor and control slots in a Manifest.
type EntryKind string

const (
	KindSensor  EntryKind = "sensor"
	KindControl EntryKind = "control"
)
