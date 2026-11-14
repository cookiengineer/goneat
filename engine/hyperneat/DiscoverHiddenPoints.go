package hyperneat

import "math"

// DiscoverHiddenPoints runs a variance-driven quadtree over the hypercube and
// returns the centers of stable regions as candidate hidden neurons.
func DiscoverHiddenPoints(cppn *CPPN, options ESEvolvableOptions) ([]Point, error) {

	if cppn == nil {
		return nil, nil
	}
	if options.Width <= 0 {
		options.Width = 2
	}
	if options.Height <= 0 {
		options.Height = options.Width
	}
	if options.InitialDepth < 1 {
		options.InitialDepth = 1
	}
	if options.MaximalDepth < options.InitialDepth {
		options.MaximalDepth = options.InitialDepth
	}

	root := &quadNode{x: 0, y: 0, size: math.Max(options.Width, options.Height)}
	if err := root.evaluate(cppn); err == nil {

		if err := expandQuadtree(root, 1, options, cppn); err == nil {

			var points []Point
			collectHidden(root, options, &points)
			return points, nil

		} else {
			return nil, err
		}

	} else {
		return nil, err
	}

}
