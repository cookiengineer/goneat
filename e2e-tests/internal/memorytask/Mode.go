package memorytask

// Mode selects the controller/memory wiring for a comparison run.
type Mode int

// String returns a readable mode name.
func (m Mode) String() string {

	switch m {

	case ModeMemory:
		return "memory"

	case ModeNoMemory:
		return "no-memory"

	case ModeNoRead:
		return "no-read"

	case ModeNoWrite:
		return "no-write"

	default:
		return "unknown"

	}

}
