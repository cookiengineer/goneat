package pointclassifier

// NodeView is a JSON-friendly view of one network node for the browser graph.
type NodeView struct {
	ID         int     `json:"id"`
	Type       string  `json:"type"`
	Activation string  `json:"activation"`
	Label      string  `json:"label"`
	Value      float64 `json:"value"`
	Column     int     `json:"column"`
	Used       bool    `json:"used"`
}
