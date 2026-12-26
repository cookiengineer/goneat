package controller

// RunOptions controls rollout recording.
type RunOptions struct {
	// Capture retains every tick, including forward caches for BPTT.
	Capture bool
}
