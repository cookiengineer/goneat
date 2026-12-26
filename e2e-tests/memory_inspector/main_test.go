package main_test

import . "github.com/cookiengineer/goneat/examples/memory_inspector/demo"
import "encoding/json"
import "math"
import "reflect"
import "testing"

func trainedSession(t *testing.T) *Session {

	t.Helper()
	session, err := NewSession(DefaultConfig())
	if err != nil {
		t.Fatalf("new session: %v", err)
	}
	if err := session.Train(DefaultConfig().Epochs); err != nil {
		t.Fatalf("train: %v", err)
	}
	return session

}

func TestTrainingProducesLearnedBaseline(t *testing.T) {

	config := DefaultConfig()
	if config.Epochs > 120 {
		t.Fatalf("default training budget %d is too slow for the browser demo", config.Epochs)
	}
	session := trainedSession(t)
	state := session.State()

	if math.IsNaN(state.Stats.Loss) == true || math.IsInf(state.Stats.Loss, 0) == true {
		t.Fatalf("non-finite loss: %v", state.Stats.Loss)
	}
	if state.Stats.Accuracy < 0.875 {
		t.Fatalf("accuracy %.4f, want at least 0.875", state.Stats.Accuracy)
	}
	if state.Stats.Trained != true {
		t.Fatalf("session is not marked as trained")
	}
	if len(state.Trace) != 4 {
		t.Fatalf("trace has %d ticks, want 4", len(state.Trace))
	}
	last := state.Trace[len(state.Trace)-1]
	episode := TaskEpisodes()[config.TraceEpisode]
	if last.Action != episode.Episode.Target {
		t.Fatalf("query action %d, want %d", last.Action, episode.Episode.Target)
	}
	if reflect.DeepEqual(last.StateAfter, state.Inspector.State) == false {
		t.Fatalf("inspector does not start from the learned final memory state")
	}
	if reflect.DeepEqual(last.StateAfter, last.StateAfter.Clone()) == false {
		t.Fatalf("state clone differs from source")
	}

	initial, err := NewSession(config)
	if err != nil {
		t.Fatalf("new initial session: %v", err)
	}
	if reflect.DeepEqual(initial.Baseline().Memory, session.Baseline().Memory) == true {
		t.Fatalf("training did not modify the learned memory contents")
	}

	payload, err := json.Marshal(state)
	if err != nil {
		t.Fatalf("marshal state: %v", err)
	}
	if len(payload) == 0 {
		t.Fatalf("empty state payload")
	}

}

func TestTrainingIsDeterministic(t *testing.T) {

	first := trainedSession(t)
	second := trainedSession(t)
	first_state := first.State()
	second_state := second.State()

	if first_state.Stats.Accuracy != second_state.Stats.Accuracy || first_state.Stats.Loss != second_state.Stats.Loss {
		t.Fatalf("metrics differ: %+v vs %+v", first_state.Stats, second_state.Stats)
	}
	if reflect.DeepEqual(first_state.Inspector.State, second_state.Inspector.State) == false {
		t.Fatalf("learned memory differs between identical runs")
	}
	if reflect.DeepEqual(first_state.Graph, second_state.Graph) == false {
		t.Fatalf("controller graph differs between identical runs")
	}
	if reflect.DeepEqual(first_state.CPPN, second_state.CPPN) == false {
		t.Fatalf("cppn graph differs between identical runs")
	}

}

func TestDirectReadLeavesMemoryCellsUnchanged(t *testing.T) {

	session := trainedSession(t)
	baseline := session.Baseline().Clone()
	key := []float64{1, 0, 0}
	if err := session.Read(key, 4); err != nil {
		t.Fatalf("read: %v", err)
	}
	state := session.State()
	action := state.Inspector.LastAction
	if action == nil || action.Kind != "read" {
		t.Fatalf("missing read action")
	}
	if len(action.ChangedCells) != 0 {
		t.Fatalf("read changed %d memory cells", len(action.ChangedCells))
	}
	if reflect.DeepEqual(state.Inspector.State.Memory, baseline.Memory) == false {
		t.Fatalf("read modified memory cells")
	}
	if len(action.ReadSlots) == 0 {
		t.Fatalf("read did not highlight any slot")
	}
	sum := 0.0
	for _, value := range action.After.ReadWeighting {

		if math.IsNaN(value) == true || math.IsInf(value, 0) == true {
			t.Fatalf("non-finite read weighting")
		}
		sum += value

	}
	if math.Abs(sum-1) > 1e-9 {
		t.Fatalf("read weighting sums to %g, want 1", sum)
	}
	for _, value := range action.Readout {
		if math.IsNaN(value) == true || math.IsInf(value, 0) == true {
			t.Fatalf("non-finite readout")
		}
	}

}

func TestDirectWriteHighlightsChangesAndRestores(t *testing.T) {

	session := trainedSession(t)
	baseline := session.Baseline().Clone()
	key := []float64{1, 0, 0}
	value := []float64{0.5, -0.25, 0.75}
	if err := session.Write(key, value, 4, "allocate", true); err != nil {
		t.Fatalf("write: %v", err)
	}
	state := session.State()
	action := state.Inspector.LastAction
	if action == nil || action.Kind != "write" {
		t.Fatalf("missing write action")
	}
	if len(action.ChangedCells) == 0 {
		t.Fatalf("write did not record changed cells")
	}
	if len(action.WrittenSlots) == 0 {
		t.Fatalf("write did not record selected slots")
	}
	for _, change := range action.ChangedCells {

		index := change.Slot*MemoryWidth + change.Dim
		if math.Abs(action.After.Memory[index]-change.After) > 1e-12 {
			t.Fatalf("change record does not match updated cell %d", index)
		}
		if math.Abs((change.After-change.Before)-change.Delta) > 1e-12 {
			t.Fatalf("change delta does not match cell %d", index)
		}

	}
	if reflect.DeepEqual(state.Inspector.State.Memory, baseline.Memory) == true {
		t.Fatalf("write did not modify memory")
	}

	if err := session.Read(key, 4); err != nil {
		t.Fatalf("read after write: %v", err)
	}
	after_read := session.State().Inspector.State.Clone()
	if err := session.ResetInspector(); err != nil {
		t.Fatalf("reset inspector: %v", err)
	}
	restored := session.State()
	if restored.Inspector.LastAction != nil {
		t.Fatalf("reset inspector kept last action")
	}
	if reflect.DeepEqual(restored.Inspector.State, baseline) == false {
		t.Fatalf("reset inspector did not restore learned baseline")
	}
	if reflect.DeepEqual(after_read.Memory, baseline.Memory) == true {
		t.Fatalf("test did not exercise a modified inspector state")
	}

}

func TestDirectOperationValidation(t *testing.T) {

	session, err := NewSession(DefaultConfig())
	if err != nil {
		t.Fatalf("new session: %v", err)
	}
	if err := session.Read([]float64{1}, 4); err == nil {
		t.Fatalf("short read key was accepted")
	}
	if err := session.Read([]float64{1, 0, 0}, math.NaN()); err == nil {
		t.Fatalf("NaN read strength was accepted")
	}
	if err := session.Write([]float64{1, 0, 0}, []float64{1}, 4, "allocate", false); err == nil {
		t.Fatalf("short write value was accepted")
	}
	if err := session.Write([]float64{1, 0, 0}, []float64{1, 0, 0}, 4, "slot", false); err == nil {
		t.Fatalf("unknown addressing mode was accepted")
	}
	if err := session.Read([]float64{1, 0, 0}, 4); err != nil {
		t.Fatalf("valid read failed: %v", err)
	}

}

func TestConfigValidation(t *testing.T) {

	config := DefaultConfig()
	config.Epochs = 0
	if err := config.Validate(); err == nil {
		t.Fatalf("zero epochs accepted")
	}
	config = DefaultConfig()
	config.TraceEpisode = len(TaskEpisodes())
	if err := config.Validate(); err == nil {
		t.Fatalf("out-of-range trace episode accepted")
	}

}
