package hyperneat

import "sort"

func sortPoints(points []Point) []Point {

	copied := append([]Point(nil), points...)
	sort.SliceStable(copied, func(i, j int) bool {
		if copied[i].Y == copied[j].Y {

			if copied[i].X == copied[j].X {

				return copied[i].Z < copied[j].Z
			} else {
				return copied[i].X < copied[j].X
			}
		} else {
			return copied[i].Y < copied[j].Y
		}

	})
	return copied

}
