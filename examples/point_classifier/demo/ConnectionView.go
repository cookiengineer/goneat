package pointclassifier

// ConnectionView is a JSON-friendly view of one genome connection.
type ConnectionView struct {
	Innovation int     `json:"innovation"`
	In         int     `json:"in"`
	Out        int     `json:"out"`
	Weight     float64 `json:"weight"`
	Enabled    bool    `json:"enabled"`
}
