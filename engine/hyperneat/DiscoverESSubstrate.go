package hyperneat

import "errors"
import "strconv"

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

	if cppn != nil {

		if layout != nil {

			var points []Point
			var pending []esPendingEdge

			for input_index := 0; input_index < layout.InputCount(); input_index++ {

				source, err := layout.NodePosition(input_index, NodeInput)
				if err == nil {

					discovered, err := discoverQuadtreePoints(cppnScalarQuery(cppn, source), options)
					if err == nil {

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

					} else {
						return nil, err
					}

				} else {
					return nil, err
				}

			}

			if layout.BiasCount() > 0 {

				bias, err := layout.NodePosition(0, NodeBias)
				if err == nil {

					discovered, err := discoverQuadtreePoints(cppnScalarQuery(cppn, bias), options)
					if err == nil {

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

					} else {
						return nil, err
					}

				} else {
					return nil, err
				}

			}

			for output_index := 0; output_index < layout.OutputCount(); output_index++ {

				target, err := layout.NodePosition(output_index, NodeOutput)
				if err == nil {

					discovered, err := discoverQuadtreePoints(reverseScalarQuery(cppn, target), options)
					if err == nil {

						discovered = uniquePoints(discovered)
						points = append(points, discovered...)

					} else {
						return nil, err
					}

				} else {
					return nil, err
				}

			}

			hidden_points := uniquePoints(points)

			// Phase 2: hidden-to-hidden discovery over iteration levels.
			frontier := append([]Point(nil), hidden_points...)
			for iteration := 0; iteration < options.IterationLevel; iteration++ {

				var newly []Point
				var discovered_edges []esPendingEdge
				for _, source := range frontier {

					discovered, err := discoverQuadtreePoints(cppnScalarQuery(cppn, source), options)
					if err == nil {

						for _, target := range discovered {
							if target.Y > source.Y+1e-9 {

								discovered_edges = append(discovered_edges, esPendingEdge{
									source_type:  NodeHidden,
									source_point: source,
									target_type:  NodeHidden,
									target_point: target,
								})
								newly = append(newly, target)

							} else {
								continue
							}

						}
					} else {
						return nil, err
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
					if ok == true {

						source_index = index
					} else {
						continue
					}

				}
				target_index := edge.target_index
				if edge.target_type == NodeHidden {

					index, ok := hidden_indices[esKey(edge.target_point)]
					if ok == true {

						target_index = index
					} else {
						continue
					}

				}
				key := strconv.Itoa(int(edge.source_type)) + ":" + strconv.Itoa(source_index) + "->" + strconv.Itoa(int(edge.target_type)) + ":" + strconv.Itoa(target_index)
				if seen_edges[key] != true {

					seen_edges[key] = true
					edges = append(edges, SubstrateEdge{
						SourceType:  edge.source_type,
						SourceIndex: source_index,
						TargetType:  edge.target_type,
						TargetIndex: target_index,
					})

				} else {
					continue
				}

			}

			clean_points, clean_edges := cleanESSubstrate(hidden_points, edges)
			return &ESSubstrate{HiddenPoints: clean_points, Edges: clean_edges}, nil

		} else {
			return nil, errors.New("hyperneat.DiscoverESSubstrate: nil layout")
		}
	} else {
		return nil, errors.New("hyperneat.DiscoverESSubstrate: nil cppn")
	}

}
