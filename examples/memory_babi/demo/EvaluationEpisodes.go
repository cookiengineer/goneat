package memorybabi

// EvaluationEpisodes returns held-out stories with three to five facts.
func EvaluationEpisodes(seed int64) []Episode {

	three := GenerateEpisodes(seed+202, 16, 3, 3)
	four := GenerateEpisodes(seed+212, 16, 4, 4)
	five := GenerateEpisodes(seed+222, 16, 5, 5)
	result := append(three, four...)
	return append(result, five...)

}
