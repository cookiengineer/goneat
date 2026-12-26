package hyperneat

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
