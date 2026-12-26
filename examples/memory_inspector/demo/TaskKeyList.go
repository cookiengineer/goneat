package memorydemo

// TaskKeyList and TaskValueList are the small fixed alphabets of the task.
func TaskKeyList() []TaskKey {
	return []TaskKey{
		{Name: "A", X: 1, Y: 0},
		{Name: "B", X: 0, Y: 1},
	}
}
