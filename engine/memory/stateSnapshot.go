package memory

type stateSnapshot struct {
	Format  string `json:"format"`
	Version int    `json:"version"`
	State   State  `json:"state"`
}
