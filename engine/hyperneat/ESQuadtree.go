package hyperneat

type esQuadNode struct {
	x, y          float64
	width, height float64
}

func (n *esQuadNode) children() [4]esQuadNode {
	half_width := n.width / 2
	half_height := n.height / 2
	quarter_width := n.width / 4
	quarter_height := n.height / 4
	return [4]esQuadNode{
		{x: n.x - quarter_width, y: n.y - quarter_height, width: half_width, height: half_height},
		{x: n.x + quarter_width, y: n.y - quarter_height, width: half_width, height: half_height},
		{x: n.x - quarter_width, y: n.y + quarter_height, width: half_width, height: half_height},
		{x: n.x + quarter_width, y: n.y + quarter_height, width: half_width, height: half_height},
	}
}

func esVariance(values [4]float64) float64 {
	mean := (values[0] + values[1] + values[2] + values[3]) / 4
	total := 0.0
	for _, value := range values {
		difference := value - mean
		total += difference * difference
	}
	return total / 4
}

func esSpread(values [4]float64) float64 {
	minimum, maximum := values[0], values[0]
	for _, value := range values[1:] {
		if value < minimum {
			minimum = value
		}
		if value > maximum {
			maximum = value
		}
	}
	return maximum - minimum
}

type esEvaluateFunc func(x, y float64) (float64, error)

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
			if err != nil {
				return err
			}
			weights[index] = weight
		}
		variance := esVariance(weights)
		should_subdivide := depth < options.MaximalDepth && (depth < options.InitialDepth || variance > options.DivisionThreshold)
		if should_subdivide == true {
			for _, child := range children {
				if err := expand(child, depth+1); err != nil {
					return err
				}
			}
			return nil
		}
		if variance <= options.VarianceThreshold && esSpread(weights) <= options.BandingThreshold {
			points = append(points, Point{X: node.x, Y: node.y, Z: 0})
		}
		return nil

	}

	if err := expand(root, 0); err != nil {
		return nil, err
	}
	return points, nil

}
