package adapter

import "math"

func denormalizeOrdinal(value float64, count int) int {

	if count > 1 {

		index := int(math.Round((clampUnit(value) + 1) / 2 * float64(count-1)))

		if index < 0 {
			return 0
		} else if index >= count {
			return count - 1
		} else {
			return index
		}

	} else {
		return 0
	}

}
