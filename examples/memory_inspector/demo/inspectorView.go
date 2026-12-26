package memorydemo

import "github.com/cookiengineer/goneat/engine/memory"

type inspectorView struct {
	State      memory.State `json:"state"`
	LastAction *actionView  `json:"last_action,omitempty"`
}
