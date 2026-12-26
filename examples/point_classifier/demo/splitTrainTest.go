package pointclassifier

func splitTrainTest(points []Point, train_fraction float64) ([]Point, []Point) {
	if len(points) >= 4 {

		train_count := int(float64(len(points)) * train_fraction)
		if train_count < 2 {
			train_count = 2
		}
		if train_count >= len(points) {
			train_count = len(points) - 1
		}
		return append([]Point(nil), points[:train_count]...), append([]Point(nil), points[train_count:]...)

	} else {
		return append([]Point(nil), points...), nil
	}

}
