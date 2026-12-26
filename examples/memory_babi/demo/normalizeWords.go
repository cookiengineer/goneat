package memorybabi

import "strings"

func normalizeWords(text string) []string {

	fields := strings.Fields(strings.ToLower(strings.TrimSpace(text)))
	words := make([]string, 0, len(fields))
	for _, field := range fields {

		word := strings.Trim(field, ".,!?;:")
		if word != "" {
			words = append(words, word)
		}

	}
	return words

}
