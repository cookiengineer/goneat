package memorybabi

// SessionState is the complete JSON document consumed by the browser demo.
type SessionState struct {
	Config   Config             `json:"config"`
	Stats    statsView          `json:"stats"`
	Memory   memoryConfigView   `json:"memory"`
	Layout   signalLayoutView   `json:"layout"`
	Signals  []signalInfo       `json:"signals"`
	History  []historyEntryView `json:"history"`
	Facts    []factView         `json:"facts"`
	People   []Person           `json:"people"`
	Places   []Place            `json:"places"`
	Examples []string           `json:"examples"`
}
