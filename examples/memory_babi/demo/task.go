package memorybabi

import (
	"fmt"

	"github.com/cookiengineer/goneat/engine/random"
)

// Person and Place describe the small closed vocabulary of the mini bAbI
// single-fact task. Person indices select person features; Place indices are
// also the action classes predicted at the query tick.
type Person struct {
	ID    string `json:"id"`
	Label string `json:"label"`
}

type Place struct {
	ID    string `json:"id"`
	Label string `json:"label"`
}

var people = []Person{
	{ID: "mary", Label: "Mary"},
	{ID: "john", Label: "John"},
	{ID: "alice", Label: "Alice"},
}

var places = []Place{
	{ID: "kitchen", Label: "kitchen"},
	{ID: "garden", Label: "garden"},
	{ID: "office", Label: "office"},
}

const (
	PersonCount = 3
	PlaceCount  = 3

	TokenPersonBase = 0
	TokenAt         = 3
	TokenPlaceBase  = 4
	TokenAsk        = 7
	TokenAnswer     = 8
	TokenEnd        = 9
	TokenCount      = 10

	// ObservationCount is the sentence-level model input: one-hot person,
	// one-hot place (statements only), and one query/statement flag.
	ObservationCount = PersonCount + PlaceCount + 1
	QueryFlagIndex   = PersonCount + PlaceCount
)

// PersonList and PlaceList return copies of the supported vocabularies.
func PersonList() []Person { return append([]Person(nil), people...) }

func PlaceList() []Place { return append([]Place(nil), places...) }

// TokenLabel returns the canonical token label shown in the UI.
func TokenLabel(token int) string {

	switch {
	case token >= TokenPersonBase && token < TokenPersonBase+PersonCount:
		return "PERSON:" + people[token-TokenPersonBase].ID
	case token == TokenAt:
		return "AT"
	case token >= TokenPlaceBase && token < TokenPlaceBase+PlaceCount:
		return "PLACE:" + places[token-TokenPlaceBase].ID
	case token == TokenAsk:
		return "ASK"
	case token == TokenAnswer:
		return "ANSWER"
	case token == TokenEnd:
		return "END"
	default:
		return fmt.Sprintf("TOKEN(%d)", token)
	}

}

// TokenKind classifies a token for compact UI labels.
func TokenKind(token int) string {

	switch {
	case token >= TokenPersonBase && token < TokenPersonBase+PersonCount:
		return "person"
	case token == TokenAt:
		return "relation"
	case token >= TokenPlaceBase && token < TokenPlaceBase+PlaceCount:
		return "place"
	case token == TokenAsk:
		return "ask"
	case token == TokenAnswer:
		return "answer"
	case token == TokenEnd:
		return "end"
	default:
		return "unknown"
	}

}

// Fact is one canonical statement: Person is at Place.
type Fact struct {
	Person int `json:"person"`
	Place  int `json:"place"`
}

func (f Fact) Text() string {
	return fmt.Sprintf("%s is in the %s.", people[f.Person].Label, places[f.Place].Label)
}

// StatementTokens returns canonical parser tokens for one statement.
func StatementTokens(fact Fact) []int {
	return []int{
		TokenPersonBase + fact.Person,
		TokenAt,
		TokenPlaceBase + fact.Place,
		TokenEnd,
	}
}

// QuestionTokens returns canonical parser tokens for one question.
func QuestionTokens(person int) []int {
	return []int{TokenAsk, TokenPersonBase + person, TokenAnswer}
}

// StatementObservation encodes one sentence as a model observation.
func StatementObservation(fact Fact) []float64 {
	observation := make([]float64, ObservationCount)
	if fact.Person >= 0 && fact.Person < PersonCount {
		observation[fact.Person] = 1
	}
	if fact.Place >= 0 && fact.Place < PlaceCount {
		observation[PersonCount+fact.Place] = 1
	}
	return observation
}

// QuestionObservation encodes one question as a model observation.
func QuestionObservation(person int) []float64 {
	observation := make([]float64, ObservationCount)
	if person >= 0 && person < PersonCount {
		observation[person] = 1
	}
	observation[QueryFlagIndex] = 1
	return observation
}

// Episode is one complete training or evaluation story with a question.
type Episode struct {
	Index        int
	Facts        []Fact
	QueryPerson  int
	TargetPlace  int
	Tokens       []int
	Observations [][]float64
	Targets      []int
	Label        string
}

func encodeObservations(facts []Fact, queryPerson int) [][]float64 {
	observations := make([][]float64, 0, len(facts)+1)
	for _, fact := range facts {
		observations = append(observations, StatementObservation(fact))
	}
	observations = append(observations, QuestionObservation(queryPerson))
	return observations
}

// BuildEpisode constructs an episode from a fact sequence and a query person.
// The target is the most recent fact about that person.
func BuildEpisode(index int, facts []Fact, queryPerson int) (Episode, error) {

	if queryPerson < 0 || queryPerson >= PersonCount {
		return Episode{}, fmt.Errorf("task: query person %d out of range", queryPerson)
	}
	if len(facts) == 0 {
		return Episode{}, fmt.Errorf("task: story has no facts")
	}
	target := -1
	tokens := make([]int, 0, len(facts)*4+3)
	for _, fact := range facts {
		if fact.Person < 0 || fact.Person >= PersonCount || fact.Place < 0 || fact.Place >= PlaceCount {
			return Episode{}, fmt.Errorf("task: invalid fact %+v", fact)
		}
		if fact.Person == queryPerson {
			target = fact.Place
		}
		tokens = append(tokens, StatementTokens(fact)...)
	}
	if target < 0 {
		return Episode{}, fmt.Errorf("task: query person is not in the story")
	}
	tokens = append(tokens, QuestionTokens(queryPerson)...)
	observations := encodeObservations(facts, queryPerson)
	targets := make([]int, len(observations))
	for i := range targets {
		targets[i] = -1
	}
	targets[len(targets)-1] = target
	episode := Episode{
		Index:        index,
		Facts:        append([]Fact(nil), facts...),
		QueryPerson:  queryPerson,
		TargetPlace:  target,
		Tokens:       tokens,
		Observations: observations,
		Targets:      targets,
		Label:        fmt.Sprintf("query %s -> %s (%d facts)", people[queryPerson].Label, places[target].Label, len(facts)),
	}
	return episode, nil

}

// GenerateEpisodes deterministically generates a balanced set of single-fact
// stories. The same seed always yields the same episodes.
func GenerateEpisodes(seed int64, count, minFacts, maxFacts int) []Episode {

	if count < 1 {
		return nil
	}
	if minFacts < 1 {
		minFacts = 1
	}
	if maxFacts < minFacts {
		maxFacts = minFacts
	}
	rng := random.New(seed)
	episodes := make([]Episode, 0, count)
	for index := 0; index < count; index++ {
		query := index % PersonCount
		target := (index / PersonCount) % PlaceCount
		factCount := minFacts + rng.Intn(maxFacts-minFacts+1)
		facts := make([]Fact, factCount)
		targetIndex := rng.Intn(factCount)
		hasDistractor := false
		for factIndex := 0; factIndex < factCount; factIndex++ {
			if factIndex == targetIndex {
				facts[factIndex] = Fact{Person: query, Place: target}
				continue
			}
			person := rng.Intn(PersonCount)
			place := rng.Intn(PlaceCount)
			if !hasDistractor {
				// Guarantee at least one fact about another person so the task
				// cannot be solved by tracking only one row.
				offset := 1 + rng.Intn(PersonCount-1)
				person = (query + offset) % PersonCount
				hasDistractor = true
			} else if factIndex > targetIndex && person == query {
				// A later fact must not overwrite the target.
				person = (query + 1 + rng.Intn(PersonCount-1)) % PersonCount
			}
			facts[factIndex] = Fact{Person: person, Place: place}
		}
		episode, err := BuildEpisode(index, facts, query)
		if err != nil {
			continue
		}
		episodes = append(episodes, episode)
	}
	return episodes

}

func enumerateEpisodes(factCount, limit int) []Episode {

	if factCount < 1 || limit < 1 {
		return nil
	}
	result := make([]Episode, 0, limit)
	prefix := make([]Fact, 0, factCount)
	var visit func(remaining int)
	visit = func(remaining int) {
		if len(result) >= limit {
			return
		}
		if remaining == 0 {
			for query := 0; query < PersonCount && len(result) < limit; query++ {
				present := false
				for _, fact := range prefix {
					if fact.Person == query {
						present = true
						break
					}
				}
				if !present {
					continue
				}
				episode, err := BuildEpisode(len(result), prefix, query)
				if err == nil {
					result = append(result, episode)
				}
			}
			return
		}
		for person := 0; person < PersonCount && len(result) < limit; person++ {
			for place := 0; place < PlaceCount && len(result) < limit; place++ {
				prefix = append(prefix, Fact{Person: person, Place: place})
				visit(remaining - 1)
				prefix = prefix[:len(prefix)-1]
			}
		}
	}
	visit(factCount)
	return result

}

// TrainingEpisodes returns the deterministic mini-bAbI training set: a
// systematic slice of ordered two-fact and three-fact stories with overlapping
// people and places, including updates and distractors.
func TrainingEpisodes(seed int64) []Episode {
	return GenerateEpisodes(seed+101, 1000, 2, 5)
}

// EvaluationEpisodes returns held-out stories with three to five facts.
func EvaluationEpisodes(seed int64) []Episode {
	three := GenerateEpisodes(seed+202, 16, 3, 3)
	four := GenerateEpisodes(seed+212, 16, 4, 4)
	five := GenerateEpisodes(seed+222, 16, 5, 5)
	result := append(three, four...)
	return append(result, five...)
}
