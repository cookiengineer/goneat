package memorydemo

// GraphView contains everything the SVG visualizer needs.
type GraphView struct {
	Nodes       []NodeView       `json:"nodes"`
	Connections []ConnectionView `json:"connections"`
	NodeCount   int              `json:"node_count"`
	LinkCount   int              `json:"link_count"`
}
