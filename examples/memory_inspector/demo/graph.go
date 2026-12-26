package memorydemo

import "github.com/cookiengineer/goneat/engine/neat"
import "sort"
import "strconv"

// NodeView is a JSON-friendly view of one network node for the browser graph.
type NodeView struct {
	ID         int     `json:"id"`
	Type       string  `json:"type"`
	Activation string  `json:"activation"`
	Label      string  `json:"label"`
	Value      float64 `json:"value"`
	Column     int     `json:"column"`
	Used       bool    `json:"used"`
}

// ConnectionView is a JSON-friendly view of one genome connection.
type ConnectionView struct {
	Innovation int     `json:"innovation"`
	In         int     `json:"in"`
	Out        int     `json:"out"`
	Weight     float64 `json:"weight"`
	Enabled    bool    `json:"enabled"`
}

// GraphView contains everything the SVG visualizer needs.
type GraphView struct {
	Nodes       []NodeView       `json:"nodes"`
	Connections []ConnectionView `json:"connections"`
	NodeCount   int              `json:"node_count"`
	LinkCount   int              `json:"link_count"`
}

// BuildGraphView evaluates a genome on inputs and returns a renderable graph
// with semantic input/output labels and current node activation values.
func BuildGraphView(genome *neat.Genome, inputs []float64, inputLabels, outputLabels []string) GraphView {

	if genome == nil {
		return GraphView{}
	}
	network, err := neat.NewNetwork(genome)
	if err != nil {
		return GraphView{}
	}
	values := make([]float64, network.InputCount())
	for i := range values {
		if i < len(inputs) {
			values[i] = inputs[i]
		}
	}
	outputs := make([]float64, network.OutputCount())
	_ = network.Activate(values, outputs)

	depth := make(map[int]int, len(genome.Nodes))
	for _, node := range genome.Nodes {
		depth[node.ID] = 0
	}
	for _, id := range network.Order() {
		for _, connection := range genome.Connections {
			if connection.Enabled != true || connection.In != id {
				continue
			}
			next := depth[id] + 1
			if next > depth[connection.Out] {
				depth[connection.Out] = next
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
	output_index := 0
	nodes := make([]NodeView, 0, len(genome.Nodes))
	for _, node := range genome.Nodes {
		label := node.Type.String()
		if node.Type == neat.NodeInput {
			if input_index < len(inputLabels) {
				label = inputLabels[input_index]
			} else {
				label = "in " + strconv.Itoa(input_index)
			}
			input_index++
		} else if node.Type == neat.NodeBias {
			label = "bias"
		} else if node.Type == neat.NodeOutput {
			if output_index < len(outputLabels) {
				label = outputLabels[output_index]
			} else {
				label = "out " + strconv.Itoa(output_index)
			}
			output_index++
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
		if nodes[i].Column != nodes[j].Column {
			return nodes[i].Column < nodes[j].Column
		}
		return nodes[i].ID < nodes[j].ID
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
	}

}
