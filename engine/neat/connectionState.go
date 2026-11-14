package neat

// connectionState is one entry of the innovation mapping.
type connectionState struct {
	In         int `json:"in"`
	Out        int `json:"out"`
	Innovation int `json:"innovation"`
}
