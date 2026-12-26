package memorybabi

var people = []Person{
	{ID: "mary", Label: "Mary"},
	{ID: "john", Label: "John"},
	{ID: "alice", Label: "Alice"},
}

var places = []Place{
	{ID: "kitchen", Label: "kitchen"},
	{ID: "garden", Label: "garden"},
	{ID: "office", Label: "office"},
}

const (
	PersonCount = 3
	PlaceCount  = 3

	TokenPersonBase = 0
	TokenAt         = 3
	TokenPlaceBase  = 4
	TokenAsk        = 7
	TokenAnswer     = 8
	TokenEnd        = 9
	TokenCount      = 10

	// ObservationCount is the sentence-level model input: one-hot person,
	// one-hot place (statements only), and one query/statement flag.
	ObservationCount = PersonCount + PlaceCount + 1
	QueryFlagIndex   = PersonCount + PlaceCount
)
