package main_test

import demo "github.com/cookiengineer/goneat/examples/memory_babi/demo"
import "encoding/json"
import "reflect"
import "strings"
import "testing"

func pretrainedSession(t *testing.T) *demo.Session {

	t.Helper()
	session, err := demo.NewSession(demo.DefaultConfig())
	if err != nil {
		t.Fatalf("new pretrained session: %v", err)
	}
	return session

}

func TestPretrainedModelState(t *testing.T) {

	session := pretrainedSession(t)
	state := session.State()
	if state.Stats.Trained != true {
		t.Fatalf("pretrained session is not marked trained")
	}
	if state.Stats.Epochs != demo.DefaultConfig().Epochs {
		t.Fatalf("epochs=%d, want %d", state.Stats.Epochs, demo.DefaultConfig().Epochs)
	}
	if state.Stats.EvalAccuracy < 0.9 {
		t.Fatalf("pretrained eval accuracy %.3f, want at least 0.9", state.Stats.EvalAccuracy)
	}
	if len(state.History) != 0 {
		t.Fatalf("new session has %d history entries", len(state.History))
	}
	for _, fact := range state.Facts {
		if fact.Known == true {
			t.Fatalf("new session has known fact %+v", fact)
		}
	}
	payload, err := json.Marshal(state)
	if err != nil {
		t.Fatalf("marshal state: %v", err)
	}
	if len(payload) == 0 {
		t.Fatalf("empty state payload")
	}

}

func TestStatementSynonymCanonicalization(t *testing.T) {

	inputs := []string{
		"Mary went to the kitchen.",
		"Mary went to kitchen",
		"Mary is in the kitchen",
		"Mary moved to the kitchen!",
	}
	var expected []int
	for index, text := range inputs {

		parsed, err := demo.ParseSentence(text)
		if err != nil {
			t.Fatalf("parse %q: %v", text, err)
		}
		if parsed.Kind != demo.InputStatement {
			t.Fatalf("%q kind=%q, want statement", text, parsed.Kind)
		}
		if index == 0 {
			expected = parsed.Tokens
		} else if reflect.DeepEqual(parsed.Tokens, expected) == false {
			t.Fatalf("%q tokens=%v, want %v", text, parsed.Tokens, expected)
		}

	}
	for _, text := range []string{"Where is Mary?", "Where is Mary now", "Where did Mary go?", "Where did Mary go to"} {

		parsed, err := demo.ParseSentence(text)
		if err != nil {
			t.Fatalf("parse %q: %v", text, err)
		}
		if parsed.Kind != demo.InputQuestion {
			t.Fatalf("%q kind=%q, want question", text, parsed.Kind)
		}

	}
	if _, err := demo.ParseSentence("Susan went to the kitchen."); err == nil || strings.Contains(err.Error(), "Mary") == false {
		t.Fatalf("unknown person error = %v", err)
	}
	if _, err := demo.ParseSentence("Mary flew to the moon."); err == nil {
		t.Fatalf("unsupported statement was accepted")
	}

}

func TestInteractiveStoryHistoryAndUndo(t *testing.T) {

	session := pretrainedSession(t)
	sentences := []string{
		"Mary went to the kitchen.",
		"John is in the garden.",
		"Mary moved to the office.",
		"Where is Mary?",
	}
	for _, sentence := range sentences {
		if err := session.Submit(sentence); err != nil {
			t.Fatalf("submit %q: %v", sentence, err)
		}
	}
	state := session.State()
	if len(state.History) != len(sentences) {
		t.Fatalf("history has %d entries, want %d", len(state.History), len(sentences))
	}
	for index, entry := range state.History {

		if entry.Index != index {
			t.Fatalf("history[%d].Index=%d", index, entry.Index)
		}
		if entry.Text != sentences[index] {
			t.Fatalf("history[%d].Text=%q, want %q", index, entry.Text, sentences[index])
		}
		if len(entry.Steps) != 1 {
			t.Fatalf("history[%d] has %d sentence steps, want 1", index, len(entry.Steps))
		}
		if index > 0 && reflect.DeepEqual(state.History[index-1].After, entry.Before) == false {
			t.Fatalf("history[%d] does not start from previous turn state", index)
		}

	}
	if len(state.History[0].ChangedCells) == 0 {
		t.Fatalf("first statement did not change memory cells")
	}
	answer := state.History[3].Answer
	if answer == nil {
		t.Fatalf("question has no answer")
	}
	if answer.PredictedName != "office" || answer.TruthName != "office" || answer.Correct != true {
		t.Fatalf("unexpected answer %+v", answer)
	}
	if state.History[2].Fact == nil || state.History[2].Fact.PlaceName != "office" {
		t.Fatalf("history did not record updated fact")
	}
	for _, fact := range state.Facts {
		switch fact.PersonName {

		case "Mary":
			if fact.Known != true || fact.PlaceName != "office" {
				t.Fatalf("Mary fact=%+v", fact)
			}

		case "John":
			if fact.Known != true || fact.PlaceName != "garden" {
				t.Fatalf("John fact=%+v", fact)
			}

		default:
			if fact.Known == true {
				t.Fatalf("unexpected known fact %+v", fact)
			}

		}
	}

	// Undo the question, then undo Mary's update. Deterministic replay should
	// restore the earlier kitchen fact.
	if err := session.Undo(); err != nil {
		t.Fatalf("undo question: %v", err)
	}
	if len(session.State().History) != 3 {
		t.Fatalf("undo question left %d entries", len(session.State().History))
	}
	if err := session.Undo(); err != nil {
		t.Fatalf("undo update: %v", err)
	}
	if err := session.Submit("Where is Mary?"); err != nil {
		t.Fatalf("query after undo: %v", err)
	}
	state = session.State()
	last := state.History[len(state.History)-1]
	if last.Answer == nil || last.Answer.PredictedName != "kitchen" || last.Answer.TruthName != "kitchen" || last.Answer.Correct != true {
		t.Fatalf("answer after undo=%+v", last.Answer)
	}
	if reflect.DeepEqual(last.Before, state.History[2].Before) == false {
		t.Fatalf("undo replay did not restore the prior memory state")
	}

}

func TestRestartClearsMemoryAndFacts(t *testing.T) {

	session := pretrainedSession(t)
	if err := session.Submit("Mary went to the kitchen."); err != nil {
		t.Fatalf("submit: %v", err)
	}
	first_before := session.State().History[0].Before.Clone()
	if err := session.Submit("Where is Mary?"); err != nil {
		t.Fatalf("query: %v", err)
	}
	if err := session.RestartStory(); err != nil {
		t.Fatalf("restart: %v", err)
	}
	state := session.State()
	if len(state.History) != 0 {
		t.Fatalf("restart left %d history entries", len(state.History))
	}
	for _, fact := range state.Facts {
		if fact.Known == true {
			t.Fatalf("restart left known fact %+v", fact)
		}
	}
	if err := session.Submit("John is in the office."); err != nil {
		t.Fatalf("submit after restart: %v", err)
	}
	state = session.State()
	if reflect.DeepEqual(state.History[0].Before, first_before) == false {
		t.Fatalf("restart did not restore the unit's initial memory state")
	}

}

func TestUndoReplayMatchesDirectStory(t *testing.T) {

	undone := pretrainedSession(t)
	direct := pretrainedSession(t)
	prefix := []string{"Mary went to the kitchen.", "John is in the garden."}
	for _, sentence := range append(append([]string(nil), prefix...), "Alice moved to the office.") {
		if err := undone.Submit(sentence); err != nil {
			t.Fatalf("undo story submit: %v", err)
		}
	}
	if err := undone.Undo(); err != nil {
		t.Fatalf("undo: %v", err)
	}
	for _, sentence := range prefix {
		if err := direct.Submit(sentence); err != nil {
			t.Fatalf("direct submit: %v", err)
		}
	}
	if err := undone.Submit("Where is Mary?"); err != nil {
		t.Fatalf("undone query: %v", err)
	}
	if err := direct.Submit("Where is Mary?"); err != nil {
		t.Fatalf("direct query: %v", err)
	}
	if reflect.DeepEqual(undone.State().History, direct.State().History) == false {
		t.Fatalf("undo replay history differs from direct story")
	}

}

func TestCheckpointRoundTrip(t *testing.T) {

	session := pretrainedSession(t)
	checkpoint, err := session.Checkpoint()
	if err != nil {
		t.Fatalf("checkpoint: %v", err)
	}
	payload, err := json.Marshal(checkpoint)
	if err != nil {
		t.Fatalf("marshal checkpoint: %v", err)
	}
	loaded, err := demo.LoadCheckpoint(payload)
	if err != nil {
		t.Fatalf("load checkpoint: %v", err)
	}
	config := demo.DefaultConfig()
	config.Pretrained = false
	fresh, err := demo.NewSession(config)
	if err != nil {
		t.Fatalf("fresh session: %v", err)
	}
	if err := fresh.ApplyCheckpoint(loaded); err != nil {
		t.Fatalf("apply checkpoint: %v", err)
	}
	if fresh.State().Stats.EvalAccuracy != session.State().Stats.EvalAccuracy {
		t.Fatalf("checkpoint metrics differ")
	}
	if err := session.Submit("Mary went to the kitchen."); err != nil {
		t.Fatalf("session submit: %v", err)
	}
	if err := fresh.Submit("Mary went to the kitchen."); err != nil {
		t.Fatalf("fresh submit: %v", err)
	}
	if reflect.DeepEqual(session.State().History[0].After, fresh.State().History[0].After) == false {
		t.Fatalf("checkpoint did not reproduce inference state")
	}

}

func TestInvalidInputKeepsStoryUnchanged(t *testing.T) {

	session := pretrainedSession(t)
	if err := session.Submit("Mary went to the kitchen."); err != nil {
		t.Fatalf("submit: %v", err)
	}
	before := session.State()
	if err := session.Submit("Susan went to the kitchen."); err == nil {
		t.Fatalf("unknown person accepted")
	}
	after := session.State()
	if len(after.History) != len(before.History) {
		t.Fatalf("invalid input changed history")
	}
	if reflect.DeepEqual(after.History[0].After, before.History[0].After) == false {
		t.Fatalf("invalid input changed memory state")
	}

}
