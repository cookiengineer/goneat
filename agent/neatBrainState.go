package agent

import "github.com/cookiengineer/goneat/engine/neat"
import "encoding/json"

type neatBrainState struct {
	Genome  *neat.Genome    `json:"genome"`
	Trainer json.RawMessage `json:"trainer"`
	Loss    string          `json:"loss"`
}
