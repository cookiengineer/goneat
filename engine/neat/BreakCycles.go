package neat

// BreakCycles removes enabled connections until the genome is acyclic. Crossover
// can combine two acyclic parents into a child that contains a cycle; this
// keeps every genome evaluable as a feed-forward network (and differentiable by
// the backprop graph). Only connections that are part of a detected cycle are
// removed, preferring the newest innovation in that cycle. It returns the
// number of connections removed.
func BreakCycles(genome *Genome) int {

	removed := 0
	for {

		index, found := findCycleConnectionIndex(genome)
		if found == true {

			genome.Connections = append(genome.Connections[:index], genome.Connections[index+1:]...)
			removed++

		} else {
			return removed
		}

	}

}
