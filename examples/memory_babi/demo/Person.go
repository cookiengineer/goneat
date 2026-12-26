package memorybabi

// Person and Place describe the small closed vocabulary of the mini bAbI
// single-fact task. Person indices select person features; Place indices are
// also the action classes predicted at the query tick.
type Person struct {
	ID    string `json:"id"`
	Label string `json:"label"`
}
