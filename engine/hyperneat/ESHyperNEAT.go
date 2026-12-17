package hyperneat

import (
	"errors"
	"math"
	"sort"
	"strconv"
	"strings"
)

// ESSubstrate is the result of ES-HyperNEAT quadtree discovery. Edge indices
// refer to the layout-local node ordering (bias, input, hidden, output).
type ESSubstrate struct {
	HiddenPoints []Point
	Edges        []SubstrateEdge
}

type esPointKey string

func esKey(point Point) esPointKey {
	x := strconv.FormatInt(int64(math.Round(point.X*1e9)), 10)
	y := strconv.FormatInt(int64(math.Round(point.Y*1e9)), 10)
	z := strconv.FormatInt(int64(math.Round(point.Z*1e9)), 10)
	return esPointKey(strings.Join([]string{x, y, z}, ","))
}

func sortPoints(points []Point) []Point {
	copied := append([]Point(nil), points...)
	sort.SliceStable(copied, func(i, j int) bool {
		if copied[i].Y != copied[j].Y {
			return copied[i].Y < copied[j].Y
		}
		if copied[i].X != copied[j].X {
			return copied[i].X < copied[j].X
		}
		return copied[i].Z < copied[j].Z
	})
	return copied
}

func uniquePoints(points []Point) []Point {
	seen := make(map[esPointKey]bool, len(points))
	unique := make([]Point, 0, len(points))
	for _, point := range points {
		key := esKey(point)
		if seen[key] != true {
			seen[key] = true
			unique = append(unique, point)
		}
	}
	return sortPoints(unique)
}

func cppnScalarQuery(cppn *CPPN, source Point) esEvaluateFunc {
	return func(x, y float64) (float64, error) {
		outputs, err := cppn.Query(source, Point{X: x, Y: y, Z: 0})
		if err != nil {
			return 0, err
		}
		if len(outputs) == 0 {
			return 0, errors.New("hyperneat.DiscoverESSubstrate: cppn has no output")
		}
		return outputs[0], nil
	}
}

func reverseScalarQuery(cppn *CPPN, target Point) esEvaluateFunc {
	return func(x, y float64) (float64, error) {
		outputs, err := cppn.Query(Point{X: x, Y: y, Z: 0}, target)
		if err != nil {
			return 0, err
		}
		if len(outputs) == 0 {
			return 0, errors.New("hyperneat.DiscoverESSubstrate: cppn has no output")
		}
		return outputs[0], nil
	}
}

type esPendingEdge struct {
	source_type  NodeType
	source_index int
	source_point Point
	target_type  NodeType
	target_index int
	target_point Point
}

// DiscoverESSubstrate runs the two discovery phases of ES-HyperNEAT:
//
//   - Phase 1 discovers hidden positions from each input's outgoing CPPN
//     pattern and each output's incoming pattern.
//   - Phase 2 discovers hidden-to-hidden positions/connections over the
//     configured iteration levels.
//
// The returned connectivity is sparse and feed-forward. It can be installed on
// MappedEvolvableSubstrateLayout with SetConnections.
func DiscoverESSubstrate(cppn *CPPN, layout SubstrateLayout, options ESEvolvableOptions) (*ESSubstrate, error) {

	if cppn == nil {
		return nil, errors.New("hyperneat.DiscoverESSubstrate: nil cppn")
	}
	if layout == nil {
		return nil, errors.New("hyperneat.DiscoverESSubstrate: nil layout")
	}

	var points []Point
	var pending []esPendingEdge

	for input_index := 0; input_index < layout.InputCount(); input_index++ {

		source, err := layout.NodePosition(input_index, NodeInput)
		if err != nil {
			return nil, err
		}
		discovered, err := discoverQuadtreePoints(cppnScalarQuery(cppn, source), options)
		if err != nil {
			return nil, err
		}
		discovered = uniquePoints(discovered)
		points = append(points, discovered...)
		for _, point := range discovered {
			pending = append(pending, esPendingEdge{
				source_type:  NodeInput,
				source_index: input_index,
				target_type:  NodeHidden,
				target_point: point,
			})
		}

	}

	if layout.BiasCount() > 0 {
		bias, err := layout.NodePosition(0, NodeBias)
		if err != nil {
			return nil, err
		}
		discovered, err := discoverQuadtreePoints(cppnScalarQuery(cppn, bias), options)
		if err != nil {
			return nil, err
		}
		discovered = uniquePoints(discovered)
		points = append(points, discovered...)
		for _, point := range discovered {
			pending = append(pending, esPendingEdge{
				source_type:  NodeBias,
				source_index: 0,
				target_type:  NodeHidden,
				target_point: point,
			})
		}
	}

	for output_index := 0; output_index < layout.OutputCount(); output_index++ {

		target, err := layout.NodePosition(output_index, NodeOutput)
		if err != nil {
			return nil, err
		}
		discovered, err := discoverQuadtreePoints(reverseScalarQuery(cppn, target), options)
		if err != nil {
			return nil, err
		}
		discovered = uniquePoints(discovered)
		points = append(points, discovered...)

	}

	hidden_points := uniquePoints(points)

	// Phase 2: hidden-to-hidden discovery over iteration levels.
	frontier := append([]Point(nil), hidden_points...)
	for iteration := 0; iteration < options.IterationLevel; iteration++ {

		var newly []Point
		var discovered_edges []esPendingEdge
		for _, source := range frontier {

			discovered, err := discoverQuadtreePoints(cppnScalarQuery(cppn, source), options)
			if err != nil {
				return nil, err
			}
			for _, target := range discovered {
				if target.Y <= source.Y+1e-9 {
					continue
				}
				discovered_edges = append(discovered_edges, esPendingEdge{
					source_type:  NodeHidden,
					source_point: source,
					target_type:  NodeHidden,
					target_point: target,
				})
				newly = append(newly, target)
			}

		}
		pending = append(pending, discovered_edges...)
		existing := make(map[esPointKey]bool, len(hidden_points))
		for _, point := range hidden_points {
			existing[esKey(point)] = true
		}
		var next []Point
		for _, point := range uniquePoints(newly) {
			if existing[esKey(point)] != true {
				existing[esKey(point)] = true
				hidden_points = append(hidden_points, point)
				next = append(next, point)
			}
		}
		frontier = sortPoints(next)
		if len(frontier) == 0 {
			break
		}

	}
	hidden_points = uniquePoints(hidden_points)
	hidden_indices := make(map[esPointKey]int, len(hidden_points))
	for index, point := range hidden_points {
		hidden_indices[esKey(point)] = index
	}

	// Tie the hidden layer into outputs (Solver's CPPN threshold still
	// determines whether each candidate link is expressed).
	for hidden_index, hidden_point := range hidden_points {
		for output_index := 0; output_index < layout.OutputCount(); output_index++ {
			pending = append(pending, esPendingEdge{
				source_type:  NodeHidden,
				source_index: hidden_index,
				source_point: hidden_point,
				target_type:  NodeOutput,
				target_index: output_index,
			})
		}
	}
	// Include direct input/bias-to-output edges so canonical shortcut links
	// remain possible.
	for input_index := 0; input_index < layout.InputCount(); input_index++ {
		for output_index := 0; output_index < layout.OutputCount(); output_index++ {
			pending = append(pending, esPendingEdge{
				source_type:  NodeInput,
				source_index: input_index,
				target_type:  NodeOutput,
				target_index: output_index,
			})
		}
	}
	for bias_index := 0; bias_index < layout.BiasCount(); bias_index++ {
		for output_index := 0; output_index < layout.OutputCount(); output_index++ {
			pending = append(pending, esPendingEdge{
				source_type:  NodeBias,
				source_index: bias_index,
				target_type:  NodeOutput,
				target_index: output_index,
			})
		}
	}

	seen_edges := make(map[string]bool)
	edges := make([]SubstrateEdge, 0, len(pending))
	for _, edge := range pending {
		source_index := edge.source_index
		if edge.source_type == NodeHidden {
			index, ok := hidden_indices[esKey(edge.source_point)]
			if ok != true {
				continue
			}
			source_index = index
		}
		target_index := edge.target_index
		if edge.target_type == NodeHidden {
			index, ok := hidden_indices[esKey(edge.target_point)]
			if ok != true {
				continue
			}
			target_index = index
		}
		key := strconv.Itoa(int(edge.source_type)) + ":" + strconv.Itoa(source_index) + "->" + strconv.Itoa(int(edge.target_type)) + ":" + strconv.Itoa(target_index)
		if seen_edges[key] == true {
			continue
		}
		seen_edges[key] = true
		edges = append(edges, SubstrateEdge{
			SourceType:  edge.source_type,
			SourceIndex: source_index,
			TargetType:  edge.target_type,
			TargetIndex: target_index,
		})
	}

	clean_points, clean_edges := cleanESSubstrate(hidden_points, edges)
	return &ESSubstrate{HiddenPoints: clean_points, Edges: clean_edges}, nil

}

func cleanESSubstrate(hidden_points []Point, edges []SubstrateEdge) ([]Point, []SubstrateEdge) {

	count := len(hidden_points)
	reachable := make([]bool, count)
	can_reach_output := make([]bool, count)
	hidden_out := make([][]int, count)
	hidden_in := make([][]int, count)

	for _, edge := range edges {
		if edge.SourceType == NodeHidden && edge.TargetType == NodeHidden {
			if edge.SourceIndex >= 0 && edge.SourceIndex < count && edge.TargetIndex >= 0 && edge.TargetIndex < count {
				hidden_out[edge.SourceIndex] = append(hidden_out[edge.SourceIndex], edge.TargetIndex)
				hidden_in[edge.TargetIndex] = append(hidden_in[edge.TargetIndex], edge.SourceIndex)
			}
		}
		if edge.TargetType == NodeHidden && edge.SourceType != NodeHidden && edge.TargetIndex < count {
			reachable[edge.TargetIndex] = true
		}
		if edge.SourceType == NodeHidden && edge.TargetType == NodeOutput && edge.SourceIndex < count {
			can_reach_output[edge.SourceIndex] = true
		}
	}

	queue := make([]int, 0, count)
	for index, ok := range reachable {
		if ok == true {
			queue = append(queue, index)
		}
	}
	for len(queue) > 0 {
		current := queue[0]
		queue = queue[1:]
		for _, next := range hidden_out[current] {
			if reachable[next] != true {
				reachable[next] = true
				queue = append(queue, next)
			}
		}
	}

	queue = queue[:0]
	for index, ok := range can_reach_output {
		if ok == true {
			queue = append(queue, index)
		}
	}
	for len(queue) > 0 {
		current := queue[0]
		queue = queue[1:]
		for _, previous := range hidden_in[current] {
			if can_reach_output[previous] != true {
				can_reach_output[previous] = true
				queue = append(queue, previous)
			}
		}
	}

	keep := make([]bool, count)
	for index := range keep {
		keep[index] = reachable[index] && can_reach_output[index]
	}
	remap := make(map[int]int, count)
	clean_points := make([]Point, 0, count)
	for index, point := range hidden_points {
		if keep[index] == true {
			remap[index] = len(clean_points)
			clean_points = append(clean_points, point)
		}
	}
	clean_edges := make([]SubstrateEdge, 0, len(edges))
	for _, edge := range edges {
		if edge.SourceType == NodeHidden {
			next, ok := remap[edge.SourceIndex]
			if ok != true {
				continue
			}
			edge.SourceIndex = next
		}
		if edge.TargetType == NodeHidden {
			next, ok := remap[edge.TargetIndex]
			if ok != true {
				continue
			}
			edge.TargetIndex = next
		}
		clean_edges = append(clean_edges, edge)
	}
	return clean_points, clean_edges

}

// BuildESSolver discovers an evolvable substrate and constructs its solver.
func BuildESSolver(layout SubstrateLayout, cppn *CPPN, es_options ESEvolvableOptions, solver_options Options) (*MappedEvolvableSubstrateLayout, *Solver, error) {

	if layout == nil {
		return nil, nil, errors.New("hyperneat.BuildESSolver: nil layout")
	}
	result, err := DiscoverESSubstrate(cppn, layout, es_options)
	if err != nil {
		return nil, nil, err
	}
	mapped := NewMappedEvolvableSubstrateLayout(layout.InputCount(), layout.OutputCount())
	mapped.SetHiddenPoints(result.HiddenPoints)
	mapped.SetConnections(result.Edges)
	solver, err := NewSolver(mapped, cppn, solver_options)
	if err != nil {
		return mapped, nil, err
	}
	return mapped, solver, nil

}
