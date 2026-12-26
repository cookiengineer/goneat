package controller

import "github.com/cookiengineer/goneat/engine/memory"

// Rollout is one complete episode. Steps are populated only when RunOptions
// requested capture.
type Rollout struct {
	Steps      []Step
	FinalState memory.State
}
