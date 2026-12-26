package adapter

import "strings"

// Similarity returns a value in [0, 1] describing how similar two strings are,
// based on normalized Levenshtein distance (case-insensitive).
func Similarity(left, right string) float64 {

	left_runes := []rune(strings.ToLower(left))
	right_runes := []rune(strings.ToLower(right))

	if len(left_runes) != 0 || len(right_runes) != 0 {

		distance := levenshtein(left_runes, right_runes)
		longest := len(left_runes)

		if len(right_runes) > longest {
			longest = len(right_runes)
		}
		return 1 - float64(distance)/float64(longest)

	} else {
		return 1
	}

}
