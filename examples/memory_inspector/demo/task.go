package memorydemo

// MemoryWidth is the number of features per memory slot.
const MemoryWidth = memoryWidth

const (
	observationCount = 7 // is_write, key x, key y, value, is_query, query x, query y
	actionCount      = 2 // recalled value sign
	latentCount      = 4
	memorySlots      = 6
	memoryWidth      = 3
	memoryReadHeads  = 1
)

// Episode is one supervised observation sequence for demo training.
type Episode struct {
	Observations [][]float64
	Target       int
	Label        string
}

// TaskKey is one of the two content keys used by the associative recall task.
type TaskKey struct {
	Name string  `json:"name"`
	X    float64 `json:"x"`
	Y    float64 `json:"y"`
}

// TaskValue is one of the two scalar reward values written for a key.
type TaskValue struct {
	Label string  `json:"label"`
	Value float64 `json:"value"`
	Class int     `json:"class"`
}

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

// TaskKeyList and TaskValueList are the small fixed alphabets of the task.
func TaskKeyList() []TaskKey {
	return []TaskKey{
		{Name: "A", X: 1, Y: 0},
		{Name: "B", X: 0, Y: 1},
	}
}

func TaskValueList() []TaskValue {
	return []TaskValue{
		{Label: "-1", Value: -1, Class: 0},
		{Label: "+1", Value: 1, Class: 1},
	}
}

// TaskEpisodes enumerates all eight value/query combinations. Each episode
// writes two key/value pairs, leaves one idle tick, then queries one key.
func TaskEpisodes() []TaskEpisode {

	keys := TaskKeyList()
	values := TaskValueList()
	result := make([]TaskEpisode, 0, 8)
	for _, value_a := range values {
		for _, value_b := range values {
			for query_index, query := range keys {
				observations := [][]float64{
					{1, keys[0].X, keys[0].Y, value_a.Value, 0, 0, 0},
					{1, keys[1].X, keys[1].Y, value_b.Value, 0, 0, 0},
					{0, 0, 0, 0, 0, 0, 0},
					{0, 0, 0, 0, 1, query.X, query.Y},
				}
				target_value := value_a
				if query_index == 1 {
					target_value = value_b
				}
				target := target_value.Class
				label := "A=" + value_a.Label + ", B=" + value_b.Label + ", query " + query.Name
				result = append(result, TaskEpisode{
					Episode: Episode{
						Observations: observations,
						Target:       target,
						Label:        label,
					},
					KeyA:   keys[0],
					KeyB:   keys[1],
					ValueA: value_a,
					ValueB: value_b,
					Target: target_value,
					Query:  query,
					WriteA: 0,
					WriteB: 1,
					Read:   3,
				})
			}
		}
	}
	return result

}

func targetsFor(episode Episode) []int {

	targets := make([]int, len(episode.Observations))
	for i := range targets {
		targets[i] = -1
	}
	targets[len(targets)-1] = episode.Target
	return targets

}
