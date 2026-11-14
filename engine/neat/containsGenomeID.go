package neat

// containsGenomeID reports whether the given ID is present in the slice.
func containsGenomeID(genomes []*Genome, id int) bool {

	for _, genome := range genomes {
		if genome.ID == id {
			return true
		}
	}
	return false

}
