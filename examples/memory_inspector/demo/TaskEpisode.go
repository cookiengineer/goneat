package memorydemo

// TaskEpisode describes one write/write/query episode for both training and
// the user interface.
type TaskEpisode struct {
	Episode Episode
	KeyA    TaskKey
	KeyB    TaskKey
	ValueA  TaskValue
	ValueB  TaskValue
	Target  TaskValue
	Query   TaskKey
	WriteA  int
	WriteB  int
	Read    int
}
