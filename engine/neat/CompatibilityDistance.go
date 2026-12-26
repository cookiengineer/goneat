package neat

import "math"
import "sort"

// CompatibilityDistance measures how different two genomes are. It follows the
// NEAT formulation:
//
//	delta = c1*E/N + c2*D/N + c3*W
//
// where E is the number of excess genes, D the number of disjoint genes and W
// the average weight difference of matching genes. N is the larger genome
// size, or 1 for genomes with fewer than 20 genes to keep early distances from
// being over-diluted.
func CompatibilityDistance(a, b *Genome, excess_coefficient, disjoint_coefficient, weight_coefficient float64) float64 {

	genes_a := make(map[int]ConnectionGene, len(a.Connections))
	for _, connection := range a.Connections {
		genes_a[connection.Innovation] = connection
	}
	genes_b := make(map[int]ConnectionGene, len(b.Connections))
	for _, connection := range b.Connections {
		genes_b[connection.Innovation] = connection
	}

	max_a := maxInnovation(genes_a)
	max_b := maxInnovation(genes_b)

	// NOTE: Iterate in sorted innovation order so the accumulated weight
	// difference is independent of Go's randomized map iteration. This is
	// required for reproducible runs.
	innovations := make([]int, 0, len(genes_a)+len(genes_b))
	for innovation := range genes_a {
		innovations = append(innovations, innovation)
	}
	for innovation := range genes_b {
		if _, ok := genes_a[innovation]; ok != true {
			innovations = append(innovations, innovation)
		}
	}
	sort.Ints(innovations)

	var matching, disjoint, excess int
	var weight_difference float64

	for _, innovation := range innovations {

		gene_a, is_in_a := genes_a[innovation]
		_, is_in_b := genes_b[innovation]
		switch {

		case is_in_a == true && is_in_b == true:
			matching++
			weight_difference += math.Abs(gene_a.Weight - genes_b[innovation].Weight)

		case is_in_a == true:
			if innovation > max_b {
				excess++
			} else {
				disjoint++
			}

		default:
			if innovation > max_a {
				excess++
			} else {
				disjoint++
			}

		}

	}

	size := len(a.Connections)
	if len(b.Connections) > size {
		size = len(b.Connections)
	}
	if size < 20 {
		size = 1
	}

	distance := excess_coefficient*float64(excess)/float64(size) +
		disjoint_coefficient*float64(disjoint)/float64(size)
	if matching > 0 {
		distance += weight_coefficient * weight_difference / float64(matching)
	}
	return distance

}
