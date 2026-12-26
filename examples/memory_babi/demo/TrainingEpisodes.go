package memorybabi

// TrainingEpisodes returns the deterministic mini-bAbI training set: a
// systematic slice of ordered two-fact and three-fact stories with overlapping
// people and places, including updates and distractors.
func TrainingEpisodes(seed int64) []Episode {
	return GenerateEpisodes(seed+101, 1000, 2, 5)
}
