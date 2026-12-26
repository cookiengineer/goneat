package pointclassifier

import "github.com/cookiengineer/goneat/engine/neat"
import "sort"

// BuildGraphView evaluates a genome at the origin and returns a renderable
// graph representation with node activation values and layout columns.
func BuildGraphView(genome *neat.Genome) GraphView {

	if genome != nil {

		network, err := neat.NewNetwork(genome)
		if err == nil {

			outputs := make([]float64, network.OutputCount())
			_ = network.Activate([]float64{0, 0}, outputs)

			depth := make(map[int]int, len(genome.Nodes))
			for _, node := range genome.Nodes {
				depth[node.ID] = 0
			}
			for _, id := range network.Order() {
				for _, connection := range genome.Connections {
					if connection.Enabled == true && connection.In == id {

						next := depth[id] + 1
						if next > depth[connection.Out] {
							depth[connection.Out] = next
						}

					} else {
						continue
					}

				}
			}

			max_depth := 0
			for _, node := range genome.Nodes {
				if node.Type == neat.NodeHidden || node.Type == neat.NodeOutput {
					if depth[node.ID] > max_depth {
						max_depth = depth[node.ID]
					}
				}
			}
			if max_depth < 1 {
				max_depth = 1
			}

			used := make(map[int]bool)
			for _, connection := range genome.Connections {
				if connection.Enabled == true {

					used[connection.In] = true
					used[connection.Out] = true

				}
			}

			input_index := 0
			nodes := make([]NodeView, 0, len(genome.Nodes))
			for _, node := range genome.Nodes {

				label := node.Type.String()
				if node.Type == neat.NodeInput {

					if input_index == 0 {
						label = "x"
					} else if input_index == 1 {
						label = "y"
					}
					input_index++

				} else if node.Type == neat.NodeBias {
					label = "bias"
				} else if node.Type == neat.NodeOutput {
					label = "class"
				}
				column := 0
				switch node.Type {

				case neat.NodeInput, neat.NodeBias:
					column = 0

				case neat.NodeOutput:
					column = max_depth + 1

				default:
					column = depth[node.ID]
					if column < 1 {
						column = 1
					}
					if column > max_depth {
						column = max_depth
					}

				}
				nodes = append(nodes, NodeView{
					ID:         node.ID,
					Type:       node.Type.String(),
					Activation: node.Activation.String(),
					Label:      label,
					Value:      network.Value(node.ID),
					Column:     column,
					Used:       used[node.ID],
				})

			}
			sort.SliceStable(nodes, func(i, j int) bool {
				if nodes[i].Column == nodes[j].Column {

					return nodes[i].ID < nodes[j].ID
				} else {
					return nodes[i].Column < nodes[j].Column
				}

			})

			connections := make([]ConnectionView, 0, len(genome.Connections))
			enabled_links := 0
			for _, connection := range genome.Connections {

				if connection.Enabled == true {
					enabled_links++
				}
				connections = append(connections, ConnectionView{
					Innovation: connection.Innovation,
					In:         connection.In,
					Out:        connection.Out,
					Weight:     connection.Weight,
					Enabled:    connection.Enabled,
				})

			}
			sort.SliceStable(connections, func(i, j int) bool {
				return connections[i].Innovation < connections[j].Innovation
			})

			return GraphView{
				Nodes:       nodes,
				Connections: connections,
				NodeCount:   len(genome.Nodes),
				LinkCount:   enabled_links,
				SampleX:     0,
				SampleY:     0,
			}

		} else {
			return GraphView{}
		}

	} else {
		return GraphView{}
	}

}
