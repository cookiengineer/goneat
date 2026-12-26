package hyperneat

func discoverQuadtreePoints(evaluate esEvaluateFunc, options ESEvolvableOptions) ([]Point, error) {

	if options.Width <= 0 {
		options.Width = 2
	}
	if options.Height <= 0 {
		options.Height = options.Width
	}
	if options.InitialDepth < 0 {
		options.InitialDepth = 0
	}
	if options.MaximalDepth < options.InitialDepth {
		options.MaximalDepth = options.InitialDepth
	}

	root := esQuadNode{x: 0, y: 0, width: options.Width, height: options.Height}
	var points []Point

	var expand func(node esQuadNode, depth int) error
	expand = func(node esQuadNode, depth int) error {

		children := node.children()
		var weights [4]float64
		for index, child := range children {

			weight, err := evaluate(child.x, child.y)
			if err == nil {

				weights[index] = weight
			} else {
				return err
			}

		}
		variance := esVariance(weights)
		should_subdivide := depth < options.MaximalDepth && (depth < options.InitialDepth || variance > options.DivisionThreshold)
		if should_subdivide != true {

			if variance <= options.VarianceThreshold && esSpread(weights) <= options.BandingThreshold {
				points = append(points, Point{X: node.x, Y: node.y, Z: 0})
			}
			return nil

		} else {

			for _, child := range children {
				if err := expand(child, depth+1); err != nil {
					return err
				}
			}
			return nil

		}

	}

	if err := expand(root, 0); err == nil {

		return points, nil
	} else {
		return nil, err
	}

}
