package memorybabi

import "github.com/cookiengineer/goneat/engine/memory"

type stepView struct {
	Kind          string       `json:"kind"`
	Observation   []float64    `json:"observation"`
	StateBefore   memory.State `json:"state_before"`
	StateAfter    memory.State `json:"state_after"`
	Signals       []float64    `json:"signals"`
	Readout       []float64    `json:"readout"`
	ChangedCells  []cellChange `json:"changed_cells"`
	TopWriteSlots []int        `json:"top_write_slots"`
	TopReadSlots  []int        `json:"top_read_slots"`
	PlaceLogits   []float64    `json:"place_logits,omitempty"`
}
