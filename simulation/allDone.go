package simulation

// allDone reports whether every agent has finished.
func allDone(done []bool) bool {

	all_finished := true
	for _, is_done := range done {
		if is_done != true {
			all_finished = false
		}
	}

	return all_finished

}
