package neat

func maxInnovation(genes map[int]ConnectionGene) int {

	maximum := 0
	for innovation := range genes {
		if innovation > maximum {
			maximum = innovation
		}
	}
	return maximum

}
