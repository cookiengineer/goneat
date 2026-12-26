package memorytask

import "github.com/cookiengineer/goneat/engine/memory"

// BidirectionalConfig configures an offline ADNC-style bidirectional rollout.
// It requires the complete observation sequence before any action is produced,
// so it must not be used for causal endpoint decisions.
type BidirectionalConfig struct {
	ObservationCount    int
	ActionCount         int
	ForwardLatentCount  int
	BackwardLatentCount int
	Memory              memory.Options
	Projector           *memory.Projector
}
