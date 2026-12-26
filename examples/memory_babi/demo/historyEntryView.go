package memorybabi

import "github.com/cookiengineer/goneat/engine/memory"

type historyEntryView struct {
	Index         int          `json:"index"`
	Kind          string       `json:"kind"`
	Text          string       `json:"text"`
	Normalized    string       `json:"normalized"`
	Tokens        []TokenView  `json:"tokens"`
	Steps         []stepView   `json:"steps"`
	Before        memory.State `json:"before"`
	After         memory.State `json:"after"`
	ChangedCells  []cellChange `json:"changed_cells"`
	TopWriteSlots []int        `json:"top_write_slots"`
	TopReadSlots  []int        `json:"top_read_slots"`
	Answer        *answerView  `json:"answer,omitempty"`
	Fact          *factView    `json:"fact,omitempty"`
}
