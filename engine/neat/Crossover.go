package neat

import "github.com/cookiengineer/goneat/engine/random"
import "sort"

// Crossover produces a child from two parents using innovation alignment.
// Matching genes are inherited from either parent at random; disjoint and
// excess genes are inherited only from the fitter parent. A gene stays
// disabled only when it is disabled in both parents.
func Crossover(parent_a, parent_b *Genome, rng *random.Rand) *Genome {

	fitter, other := parent_a, parent_b
	if parent_b.Fitness > parent_a.Fitness {
		fitter, other = parent_b, parent_a
	}

	fitter_genes := make(map[int]ConnectionGene, len(fitter.Connections))
	for _, connection := range fitter.Connections {
		fitter_genes[connection.Innovation] = connection
	}
	other_genes := make(map[int]ConnectionGene, len(other.Connections))
	for _, connection := range other.Connections {
		other_genes[connection.Innovation] = connection
	}

	innovations := make([]int, 0, len(fitter_genes)+len(other_genes))
	for innovation := range fitter_genes {
		innovations = append(innovations, innovation)
	}
	for innovation := range other_genes {
		if _, ok := fitter_genes[innovation]; ok != true {
			innovations = append(innovations, innovation)
		}
	}
	sort.Ints(innovations)

	child := &Genome{
		ID:         -1,
		Nodes:      append([]NodeGene(nil), fitter.Nodes...),
		Fitness:    0,
		Generation: fitter.Generation + 1,
		Parents:    []int{fitter.ID, other.ID},
	}

	for _, innovation := range innovations {

		gene, is_in_fitter := fitter_genes[innovation]
		if is_in_fitter == true {

			if partner, is_in_other := other_genes[innovation]; is_in_other == true {

				if rng.Float64() < 0.5 {
					gene.Weight = partner.Weight
				}
				gene.Enabled = gene.Enabled || partner.Enabled

			}
			child.Connections = append(child.Connections, gene)

		}

	}

	// NOTE: A node can be referenced by an inherited connection even when the
	// node gene itself came from the other parent's topology.
	referenced := make(map[int]bool)
	for _, connection := range child.Connections {

		referenced[connection.In] = true
		referenced[connection.Out] = true

	}
	for id := range referenced {
		if child.HasNode(id) != true {
			if node := other.NodeByID(id); node != nil {
				child.Nodes = append(child.Nodes, *node)
			} else if node := fitter.NodeByID(id); node != nil {
				child.Nodes = append(child.Nodes, *node)
			}
		}
	}

	sort.Slice(child.Nodes, func(i, j int) bool { return child.Nodes[i].ID < child.Nodes[j].ID })
	sort.Slice(child.Connections, func(i, j int) bool {
		return child.Connections[i].Innovation < child.Connections[j].Innovation
	})
	// NOTE: Combining two acyclic parents can form a cycle; keep the child
	// feed-forward so it can be evaluated and differentiated.
	BreakCycles(child)
	return child

}
