package memorybabi

import (
	"errors"
	"fmt"
	"strings"
)

const (
	InputStatement = "statement"
	InputQuestion  = "question"
)

// ParsedInput is the canonical interpretation of a user sentence.
type ParsedInput struct {
	Kind       string      `json:"kind"`
	Text       string      `json:"text"`
	Normalized string      `json:"normalized"`
	Tokens     []int       `json:"tokens"`
	Person     int         `json:"person"`
	Place      int         `json:"place"`
	HasPlace   bool        `json:"has_place"`
	TokenViews []TokenView `json:"-"`
}

// TokenView is a JSON-friendly canonical token description.
type TokenView struct {
	Index int    `json:"index"`
	ID    int    `json:"id"`
	Label string `json:"label"`
	Kind  string `json:"kind"`
}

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

func personIndex(word string) int {

	for index, person := range people {
		if strings.EqualFold(word, person.ID) || strings.EqualFold(word, person.Label) {
			return index
		}
	}
	return -1

}

func placeIndex(word string) int {

	for index, place := range places {
		if strings.EqualFold(word, place.ID) || strings.EqualFold(word, place.Label) {
			return index
		}
	}
	return -1

}

func personNames() string {
	names := make([]string, 0, len(people))
	for _, person := range people {
		names = append(names, person.Label)
	}
	return strings.Join(names, ", ")
}

func placeNames() string {
	names := make([]string, 0, len(places))
	for _, place := range places {
		names = append(names, place.Label)
	}
	return strings.Join(names, ", ")
}

func tokenViews(tokens []int) []TokenView {
	views := make([]TokenView, len(tokens))
	for index, token := range tokens {
		views[index] = TokenView{
			Index: index,
			ID:    token,
			Label: TokenLabel(token),
			Kind:  TokenKind(token),
		}
	}
	return views
}

// ParseSentence interprets one supported statement or question and converts it
// to canonical model tokens.
func ParseSentence(text string) (ParsedInput, error) {

	words := normalizeWords(text)
	if len(words) == 0 {
		return ParsedInput{}, errors.New("type a statement such as “Mary went to the kitchen.” or a question such as “Where is Mary?”")
	}
	input := ParsedInput{
		Text:       strings.TrimSpace(text),
		Normalized: strings.Join(words, " "),
	}

	if words[0] == "where" {
		person := -1
		if len(words) >= 3 && words[1] == "is" {
			person = personIndex(words[2])
			if person >= 0 && (len(words) == 3 || (len(words) == 4 && words[3] == "now")) {
				input.Kind = InputQuestion
				input.Person = person
				input.Tokens = QuestionTokens(person)
				input.TokenViews = tokenViews(input.Tokens)
				return input, nil
			}
		}
		if len(words) >= 4 && words[1] == "did" && words[3] == "go" {
			person = personIndex(words[2])
			if person >= 0 && (len(words) == 4 || (len(words) == 5 && words[4] == "to")) {
				input.Kind = InputQuestion
				input.Person = person
				input.Tokens = QuestionTokens(person)
				input.TokenViews = tokenViews(input.Tokens)
				return input, nil
			}
		}
		if len(words) >= 3 {
			if candidate := personIndex(words[2]); candidate >= 0 {
				return ParsedInput{}, fmt.Errorf("unsupported question form; try “Where is %s?” or “Where did %s go?”", people[candidate].Label, people[candidate].Label)
			}
		}
		return ParsedInput{}, fmt.Errorf("unsupported question; supported people are %s. Try “Where is Mary?”", personNames())
	}

	person := personIndex(words[0])
	if person < 0 {
		return ParsedInput{}, fmt.Errorf("unknown person %q; supported people are %s", words[0], personNames())
	}
	if len(words) < 4 {
		return ParsedInput{}, fmt.Errorf("incomplete statement; try “%s went to the kitchen.” or “%s is in the garden.”", people[person].Label, people[person].Label)
	}
	placeWord := words[len(words)-1]
	place := placeIndex(placeWord)
	if place < 0 {
		return ParsedInput{}, fmt.Errorf("unknown place %q; supported places are %s", placeWord, placeNames())
	}
	relation := strings.Join(words[1:len(words)-1], " ")
	switch relation {
	case "went to", "went to the", "is in", "is in the", "moved to", "moved to the":
	default:
		return ParsedInput{}, fmt.Errorf("unsupported statement relation %q; try “went to”, “is in”, or “moved to”", relation)
	}
	fact := Fact{Person: person, Place: place}
	input.Kind = InputStatement
	input.Person = person
	input.Place = place
	input.HasPlace = true
	input.Tokens = StatementTokens(fact)
	input.TokenViews = tokenViews(input.Tokens)
	return input, nil

}
