package memorydemo

// SessionState is the complete JSON document consumed by the browser.
type SessionState struct {
	Config     Config            `json:"config"`
	Stats      statsView         `json:"stats"`
	TraceIndex int               `json:"trace_index"`
	Trace      []traceRecord     `json:"trace"`
	Inspector  inspectorView     `json:"inspector"`
	Graph      GraphView         `json:"graph"`
	CPPN       GraphView         `json:"cppn_graph"`
	Projection projectionView    `json:"projection"`
	Memory     memoryConfigView  `json:"memory"`
	Layout     signalLayoutView  `json:"layout"`
	Signals    []signalInfo      `json:"signals"`
	Episodes   []taskEpisodeView `json:"episodes"`
	Keys       []TaskKey         `json:"keys"`
	Values     []TaskValue       `json:"values"`
}
