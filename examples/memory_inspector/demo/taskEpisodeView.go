package memorydemo

type taskEpisodeView struct {
	Index  int    `json:"index"`
	Label  string `json:"label"`
	WriteA string `json:"write_a"`
	WriteB string `json:"write_b"`
	Query  string `json:"query"`
	Target string `json:"target"`
}
