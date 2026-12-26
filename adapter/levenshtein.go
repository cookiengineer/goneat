package adapter

func levenshtein(left, right []rune) int {

	if len(left) != 0 {

		if len(right) != 0 {

			previous := make([]int, len(right)+1)
			current := make([]int, len(right)+1)
			for j := range previous {
				previous[j] = j
			}

			for i := 1; i <= len(left); i++ {

				current[0] = i
				for j := 1; j <= len(right); j++ {

					cost := 1
					if left[i-1] == right[j-1] {
						cost = 0
					}
					current[j] = minInt(
						current[j-1]+1,
						minInt(previous[j]+1, previous[j-1]+cost),
					)

				}
				previous, current = current, previous

			}
			return previous[len(right)]

		} else {
			return len(left)
		}
	} else {
		return len(right)
	}

}
