package memorybabi

// TokenView is a JSON-friendly canonical token description.
type TokenView struct {
	Index int    `json:"index"`
	ID    int    `json:"id"`
	Label string `json:"label"`
	Kind  string `json:"kind"`
}
