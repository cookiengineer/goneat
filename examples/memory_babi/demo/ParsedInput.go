package memorybabi

import "errors"
import "fmt"
import "strings"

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

// ParseSentence interprets one supported statement or question and converts it
// to canonical model tokens.
func ParseSentence(text string) (ParsedInput, error) {

	words := normalizeWords(text)
	if len(words) != 0 {

		input := ParsedInput{
			Text:       strings.TrimSpace(text),
			Normalized: strings.Join(words, " "),
		}

		if words[0] != "where" {

			person := personIndex(words[0])
			if person >= 0 {

				if len(words) >= 4 {

					place_word := words[len(words)-1]
					place := placeIndex(place_word)
					if place >= 0 {

						relation := strings.Join(words[1:len(words)-1], " ")
						switch relation {

						case "went to", "went to the", "is in", "is in the", "moved to", "moved to the":

						default:
							return ParsedInput{}, fmt.Errorf("memorybabi.ParseSentence: Unsupported statement relation %q; try “went to”, “is in”, or “moved to”", relation)

						}
						fact := Fact{Person: person, Place: place}
						input.Kind = InputStatement
						input.Person = person
						input.Place = place
						input.HasPlace = true
						input.Tokens = StatementTokens(fact)
						input.TokenViews = tokenViews(input.Tokens)
						return input, nil

					} else {
						return ParsedInput{}, fmt.Errorf("memorybabi.ParseSentence: Unknown place %q; supported places are %s", place_word, placeNames())
					}

				} else {
					return ParsedInput{}, fmt.Errorf("memorybabi.ParseSentence: Incomplete statement; try “%s went to the kitchen.” or “%s is in the garden.”", people[person].Label, people[person].Label)
				}
			} else {
				return ParsedInput{}, fmt.Errorf("memorybabi.ParseSentence: Unknown person %q; supported people are %s", words[0], personNames())
			}

		} else {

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
					return ParsedInput{}, fmt.Errorf("memorybabi.ParseSentence: Unsupported question form; try “Where is %s?” or “Where did %s go?”", people[candidate].Label, people[candidate].Label)
				}
			}
			return ParsedInput{}, fmt.Errorf("memorybabi.ParseSentence: Unsupported question; supported people are %s. Try “Where is Mary?”", personNames())

		}

	} else {
		return ParsedInput{}, errors.New("type a statement such as “Mary went to the kitchen.” or a question such as “Where is Mary?”")
	}

}
