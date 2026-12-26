package hyperneat

import "errors"

func reverseScalarQuery(cppn *CPPN, target Point) esEvaluateFunc {
	return func(x, y float64) (float64, error) {

		outputs, err := cppn.Query(Point{X: x, Y: y, Z: 0}, target)
		if err == nil {

			if len(outputs) != 0 {

				return outputs[0], nil
			} else {
				return 0, errors.New("hyperneat.DiscoverESSubstrate: cppn has no output")
			}
		} else {
			return 0, err
		}

	}
}
