package memorydemo

import "github.com/cookiengineer/goneat/engine/memory"

type actionView struct {
	Kind           string       `json:"kind"`
	Key            []float64    `json:"key"`
	Value          []float64    `json:"value,omitempty"`
	Strength       float64      `json:"strength"`
	Addressing     string       `json:"addressing,omitempty"`
	Overwrite      bool         `json:"overwrite,omitempty"`
	Signals        []float64    `json:"signals"`
	Readout        []float64    `json:"readout"`
	Before         memory.State `json:"before"`
	After          memory.State `json:"after"`
	ChangedCells   []cellChange `json:"changed_cells"`
	WrittenSlots   []int        `json:"written_slots,omitempty"`
	ReadSlots      []int        `json:"read_slots,omitempty"`
	EffectiveWrite float64      `json:"effective_write_gate"`
	EffectiveAlloc float64      `json:"effective_alloc_gate"`
	EffectiveRead  float64      `json:"effective_read_strength"`
	EffectiveErase float64      `json:"effective_erase"`
}
