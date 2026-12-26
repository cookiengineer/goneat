package hyperneat

import "errors"

// BuildESSolver discovers an evolvable substrate and constructs its solver.
func BuildESSolver(layout SubstrateLayout, cppn *CPPN, es_options ESEvolvableOptions, solver_options Options) (*MappedEvolvableSubstrateLayout, *Solver, error) {

	if layout != nil {

		result, err := DiscoverESSubstrate(cppn, layout, es_options)
		if err == nil {

			mapped := NewMappedEvolvableSubstrateLayout(layout.InputCount(), layout.OutputCount())
			mapped.SetHiddenPoints(result.HiddenPoints)
			mapped.SetConnections(result.Edges)
			solver, err := NewSolver(mapped, cppn, solver_options)
			if err == nil {

				return mapped, solver, nil
			} else {
				return mapped, nil, err
			}

		} else {
			return nil, nil, err
		}

	} else {
		return nil, nil, errors.New("hyperneat.BuildESSolver: nil layout")
	}

}
