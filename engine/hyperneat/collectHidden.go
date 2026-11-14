package hyperneat

func collectHidden(node *quadNode, options ESEvolvableOptions, points *[]Point) {

	if len(node.child) == 0 {

		if variance(node.child) <= options.VarianceThreshold && nodeSpread(node.child) <= options.BandingThreshold {
			*points = append(*points, Point{X: node.x, Y: node.y, Z: 0})
		}

	} else if variance(node.child) <= options.VarianceThreshold {

		if nodeSpread(node.child) <= options.BandingThreshold {
			*points = append(*points, Point{X: node.x, Y: node.y, Z: 0})
		}

	} else {

		for _, child := range node.child {
			collectHidden(child, options, points)
		}

	}

}
