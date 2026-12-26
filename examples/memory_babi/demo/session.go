package memorybabi

import (
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/cookiengineer/goneat/engine/backprop"
	"github.com/cookiengineer/goneat/engine/memory"
	"github.com/cookiengineer/goneat/engine/memory/controller"
	"github.com/cookiengineer/goneat/engine/memory/neatbridge"
	"github.com/cookiengineer/goneat/engine/neat"
	"github.com/cookiengineer/goneat/engine/random"
)

const (
	actionCount      = PlaceCount
	latentCount      = 8
	hiddenCount      = 0
	memorySlots      = 8
	memoryWidth      = 4
	memoryReadHeads  = 1
	defaultSeed      = int64(1)
	defaultEpochs    = 100
	defaultMaxTurns  = 32
	tokenSignalLimit = 3
	changeEpsilon    = 1e-3
)

// Config controls deterministic training of the mini bAbI task.
type Config struct {
	Seed       int64 `json:"seed"`
	Epochs     int   `json:"epochs"`
	Pretrained bool  `json:"pretrained"`
}

// DefaultConfig returns the browser demo's deterministic defaults. The browser
// loads the embedded pretrained checkpoint; native tests can disable it to
// retrain from scratch.
func DefaultConfig() Config {
	return Config{Seed: defaultSeed, Epochs: defaultEpochs, Pretrained: true}
}

// Validate rejects configurations that cannot describe a training run.
func (c Config) Validate() error {
	if c.Seed < 0 {
		return fmt.Errorf("config: seed must be non-negative")
	}
	if c.Epochs < 1 || c.Epochs > 2000 {
		return fmt.Errorf("config: epochs must be within [1,2000], got %d", c.Epochs)
	}
	return nil
}

type statsView struct {
	Epochs        int     `json:"epochs"`
	TargetEpochs  int     `json:"target_epochs"`
	Loss          float64 `json:"loss"`
	TrainAccuracy float64 `json:"train_accuracy"`
	EvalAccuracy  float64 `json:"eval_accuracy"`
	Trained       bool    `json:"trained"`
	Nodes         int     `json:"nodes"`
	Connections   int     `json:"connections"`
	TrainEpisodes int     `json:"train_episodes"`
	EvalEpisodes  int     `json:"eval_episodes"`
	MaxTrainFacts int     `json:"max_train_facts"`
}

type memoryConfigView struct {
	Slots          int     `json:"slots"`
	Width          int     `json:"width"`
	ReadHeads      int     `json:"read_heads"`
	WriteHeads     int     `json:"write_heads"`
	Initialization string  `json:"initialization"`
	MagnitudeFloor float64 `json:"magnitude_floor"`
	LatentCount    int     `json:"latent_count"`
	LayerNorm      bool    `json:"layer_norm"`
}

type signalLayoutView struct {
	Count         int `json:"count"`
	WriteKey      int `json:"write_key"`
	WriteStrength int `json:"write_strength"`
	EraseVector   int `json:"erase_vector"`
	WriteVector   int `json:"write_vector"`
	AllocGate     int `json:"alloc_gate"`
	WriteGate     int `json:"write_gate"`
	ReadKeys      int `json:"read_keys"`
	ReadStrengths int `json:"read_strengths"`
	FreeGates     int `json:"free_gates"`
}

type signalInfo struct {
	Index int    `json:"index"`
	Label string `json:"label"`
	Group string `json:"group"`
}

type cellChange struct {
	Slot   int     `json:"slot"`
	Dim    int     `json:"dim"`
	Before float64 `json:"before"`
	After  float64 `json:"after"`
	Delta  float64 `json:"delta"`
}

type stepView struct {
	Kind          string       `json:"kind"`
	Observation   []float64    `json:"observation"`
	StateBefore   memory.State `json:"state_before"`
	StateAfter    memory.State `json:"state_after"`
	Signals       []float64    `json:"signals"`
	Readout       []float64    `json:"readout"`
	ChangedCells  []cellChange `json:"changed_cells"`
	TopWriteSlots []int        `json:"top_write_slots"`
	TopReadSlots  []int        `json:"top_read_slots"`
	PlaceLogits   []float64    `json:"place_logits,omitempty"`
}

type answerView struct {
	Person        int       `json:"person"`
	Predicted     int       `json:"predicted"`
	PredictedName string    `json:"predicted_name"`
	Confidence    float64   `json:"confidence"`
	Probabilities []float64 `json:"probabilities"`
	TruthKnown    bool      `json:"truth_known"`
	TruthPlace    int       `json:"truth_place"`
	TruthName     string    `json:"truth_name"`
	Correct       bool      `json:"correct"`
}

type factView struct {
	Person     int    `json:"person"`
	PersonName string `json:"person_name"`
	Place      int    `json:"place"`
	PlaceName  string `json:"place_name"`
	Known      bool   `json:"known"`
}

type historyEntryView struct {
	Index         int          `json:"index"`
	Kind          string       `json:"kind"`
	Text          string       `json:"text"`
	Normalized    string       `json:"normalized"`
	Tokens        []TokenView  `json:"tokens"`
	Steps         []stepView   `json:"steps"`
	Before        memory.State `json:"before"`
	After         memory.State `json:"after"`
	ChangedCells  []cellChange `json:"changed_cells"`
	TopWriteSlots []int        `json:"top_write_slots"`
	TopReadSlots  []int        `json:"top_read_slots"`
	Answer        *answerView  `json:"answer,omitempty"`
	Fact          *factView    `json:"fact,omitempty"`
}

// SessionState is the complete JSON document consumed by the browser demo.
type SessionState struct {
	Config   Config             `json:"config"`
	Stats    statsView          `json:"stats"`
	Memory   memoryConfigView   `json:"memory"`
	Layout   signalLayoutView   `json:"layout"`
	Signals  []signalInfo       `json:"signals"`
	History  []historyEntryView `json:"history"`
	Facts    []factView         `json:"facts"`
	People   []Person           `json:"people"`
	Places   []Place            `json:"places"`
	Examples []string           `json:"examples"`
}

// Session owns one trained model and a persistent interactive story memory.
type Session struct {
	config        Config
	ctrl          *controller.Controller
	trainer       *neatbridge.SequenceTrainer
	genome        *neat.Genome
	network       *neat.Network
	epochs        int
	loss          float64
	trainAccuracy float64
	evalAccuracy  float64
	turns         []ParsedInput
	history       []historyEntryView
	facts         []int
}

func memoryOptions(seed int64) memory.Options {
	options := memory.ADNCOptions(memorySlots, memoryWidth, memoryReadHeads, seed+5)
	options.MagnitudeFloor = 1e-3
	return options
}

func newControllerGenome(input_count, output_count, hidden_count int, seed int64) *neat.Genome {

	rng := random.New(seed)
	genome := &neat.Genome{ID: -1}
	for input := 0; input < input_count; input++ {
		genome.Nodes = append(genome.Nodes, neat.NodeGene{ID: input, Type: neat.NodeInput, Activation: neat.ActivationLinear})
	}
	bias_id := input_count
	genome.Nodes = append(genome.Nodes, neat.NodeGene{ID: bias_id, Type: neat.NodeBias, Activation: neat.ActivationLinear})
	for hidden := 0; hidden < hidden_count; hidden++ {
		genome.Nodes = append(genome.Nodes, neat.NodeGene{
			ID:         input_count + 1 + hidden,
			Type:       neat.NodeHidden,
			Activation: neat.ActivationTanh,
		})
	}
	output_base := input_count + 1 + hidden_count
	for output := 0; output < output_count; output++ {
		genome.Nodes = append(genome.Nodes, neat.NodeGene{
			ID:         output_base + output,
			Type:       neat.NodeOutput,
			Activation: neat.ActivationLinear,
		})
	}
	innovation := 1
	add := func(source, target int, weight float64) {
		genome.Connections = append(genome.Connections, neat.ConnectionGene{
			Innovation: innovation,
			In:         source,
			Out:        target,
			Weight:     weight,
			Enabled:    true,
		})
		innovation++
	}
	for source := 0; source <= input_count; source++ {
		for hidden := 0; hidden < hidden_count; hidden++ {
			add(source, input_count+1+hidden, rng.NormFloat64()*0.25)
		}
		for output := 0; output < output_count; output++ {
			add(source, output_base+output, rng.NormFloat64()*0.15)
		}
	}
	for hidden := 0; hidden < hidden_count; hidden++ {
		for output := 0; output < output_count; output++ {
			add(input_count+1+hidden, output_base+output, rng.NormFloat64()*0.2)
		}
	}
	return genome

}

// NewSession creates a deterministic untrained session.
func NewSession(config Config) (*Session, error) {
	if err := config.Validate(); err != nil {
		return nil, err
	}
	session := &Session{config: config}
	if err := session.initialize(); err != nil {
		return nil, err
	}
	if config.Pretrained == true {
		if err := applyEmbeddedCheckpoint(session); err != nil {
			return nil, err
		}
	}
	return session, nil
}

func (s *Session) initialize() error {

	memory_config := memoryOptions(s.config.Seed)
	unit, err := memory.New(memory_config)
	if err != nil {
		return err
	}
	projector, err := memory.NewProjector(latentCount, unit.Layout().Count, memory.ProjectorOptions{
		Seed:      s.config.Seed + 2,
		LayerNorm: true,
	})
	if err != nil {
		return err
	}
	ctrl, err := controller.New(controller.Config{
		ObservationCount: ObservationCount,
		ActionCount:      actionCount,
		Memory:           memory_config,
		Projection:       projector,
		LayerNorm:        true,
		Feedback:         true,
	})
	if err != nil {
		return err
	}
	genome := newControllerGenome(ctrl.InputCount(), ctrl.OutputCount(), hiddenCount, s.config.Seed+1)
	network, err := neat.NewNetwork(genome)
	if err != nil {
		return err
	}
	trainer, err := neatbridge.NewSequenceTrainer(
		ctrl,
		genome,
		backprop.NewTrainer(backprop.NewRMSProp(0.003, 0.9, 1e-8, 0, 1), 2),
		backprop.NewRMSProp(0.003, 0.9, 1e-8, 0, 1),
	)
	if err != nil {
		return err
	}
	trainer.ParameterRange = 2
	s.ctrl = ctrl
	s.trainer = trainer
	s.genome = genome
	s.network = network
	s.epochs = 0
	s.loss = 0
	s.trainAccuracy = 0
	s.evalAccuracy = 0
	s.epochs = 0
	return s.refreshMetrics()

}

// Config returns the immutable session configuration.
func (s *Session) Config() Config { return s.config }

func (s *Session) resetStoryState() error {
	s.ctrl.Reset()
	s.turns = nil
	s.history = nil
	s.facts = make([]int, len(people))
	for i := range s.facts {
		s.facts[i] = -1
	}
	return nil
}

// Reset discards the trained model and returns to the untrained state.
func (s *Session) Reset() error {
	if err := s.initialize(); err != nil {
		return err
	}
	return s.resetStoryState()
}

func argmax(values []float64) int {
	best := 0
	for i := 1; i < len(values); i++ {
		if values[i] > values[best] {
			best = i
		}
	}
	return best
}

func softmax(values []float64) []float64 {
	result := make([]float64, len(values))
	if len(values) == 0 {
		return result
	}
	maximum := values[0]
	for _, value := range values[1:] {
		if value > maximum {
			maximum = value
		}
	}
	total := 0.0
	for i, value := range values {
		result[i] = math.Exp(value - maximum)
		total += result[i]
	}
	if total <= 0 || math.IsNaN(total) || math.IsInf(total, 0) {
		return result
	}
	for i := range result {
		result[i] /= total
	}
	return result
}

func (s *Session) evaluateAccuracy(episodes []Episode) (float64, error) {
	if len(episodes) == 0 {
		return 0, nil
	}
	correct := 0
	for _, episode := range episodes {
		rollout, err := s.ctrl.Run(s.network, episode.Observations, controller.RunOptions{Capture: true})
		if err != nil {
			return 0, err
		}
		if len(rollout.Steps) != len(episode.Observations) {
			return 0, errors.New("memory_babi: rollout length mismatch")
		}
		last := rollout.Steps[len(rollout.Steps)-1]
		if argmax(last.Outputs[:actionCount]) == episode.TargetPlace {
			correct++
		}
	}
	s.ctrl.Reset()
	return float64(correct) / float64(len(episodes)), nil
}

func (s *Session) refreshMetrics() error {

	training := TrainingEpisodes(s.config.Seed)
	evaluation := EvaluationEpisodes(s.config.Seed)
	total_loss := 0.0
	for _, episode := range training {
		loss, err := s.trainer.Loss(episode.Observations, episode.Targets)
		if err != nil {
			return err
		}
		total_loss += loss
	}
	if len(training) > 0 {
		s.loss = total_loss / float64(len(training))
	}
	train_accuracy, err := s.evaluateAccuracy(training)
	if err != nil {
		return err
	}
	eval_accuracy, err := s.evaluateAccuracy(evaluation)
	if err != nil {
		return err
	}
	s.trainAccuracy = train_accuracy
	s.evalAccuracy = eval_accuracy
	return s.resetStoryState()

}

// Train runs sequence BPTT epochs on the mini bAbI training set. Training
// always clears the interactive story because memory contents belong to the
// previous model.
func (s *Session) Train(epochs int) error {

	if epochs < 1 {
		return fmt.Errorf("train: epochs must be at least 1, got %d", epochs)
	}
	if s.epochs+epochs > s.config.Epochs {
		epochs = s.config.Epochs - s.epochs
	}
	if epochs < 1 {
		return nil
	}
	training := TrainingEpisodes(s.config.Seed)
	for epoch := 0; epoch < epochs; epoch++ {
		for _, episode := range training {
			if _, err := s.trainer.TrainEpisode(episode.Observations, episode.Targets); err != nil {
				return err
			}
		}
		s.epochs++
	}
	return s.refreshMetrics()

}

func changedCells(before, after memory.State) []cellChange {
	result := make([]cellChange, 0)
	for slot := 0; slot < memorySlots; slot++ {
		for dim := 0; dim < memoryWidth; dim++ {
			index := slot*memoryWidth + dim
			if index >= len(before.Memory) || index >= len(after.Memory) {
				continue
			}
			delta := after.Memory[index] - before.Memory[index]
			if math.Abs(delta) > changeEpsilon {
				result = append(result, cellChange{
					Slot:   slot,
					Dim:    dim,
					Before: before.Memory[index],
					After:  after.Memory[index],
					Delta:  delta,
				})
			}
		}
	}
	return result
}

func topSlots(weighting []float64, limit int) []int {
	type item struct {
		slot   int
		weight float64
	}
	items := make([]item, 0, len(weighting))
	for slot, weight := range weighting {
		items = append(items, item{slot: slot, weight: weight})
	}
	sort.SliceStable(items, func(i, j int) bool {
		if items[i].weight != items[j].weight {
			return items[i].weight > items[j].weight
		}
		return items[i].slot < items[j].slot
	})
	if len(items) > limit {
		items = items[:limit]
	}
	result := make([]int, 0, len(items))
	for _, item := range items {
		if item.weight > 0 {
			result = append(result, item.slot)
		}
	}
	sort.Ints(result)
	return result
}

func aggregateSlots(steps []stepView, read bool, limit int) []int {
	totals := make([]float64, memorySlots)
	for _, step := range steps {
		weights := step.StateAfter.WriteWeighting
		if read {
			weights = step.StateAfter.ReadWeighting
		}
		for slot := 0; slot < memorySlots && slot < len(weights); slot++ {
			if weights[slot] > totals[slot] {
				totals[slot] = weights[slot]
			}
		}
	}
	return topSlots(totals, limit)
}

func (s *Session) processParsed(parsed ParsedInput, index int) (historyEntryView, error) {

	observation := StatementObservation(Fact{Person: parsed.Person, Place: parsed.Place})
	if parsed.Kind == InputQuestion {
		observation = QuestionObservation(parsed.Person)
	}
	step, err := s.ctrl.Step(s.network, observation, true)
	if err != nil {
		return historyEntryView{}, err
	}
	var logits []float64
	if parsed.Kind == InputQuestion {
		logits = append([]float64(nil), step.Outputs[:actionCount]...)
	}
	view := stepView{
		Kind:          parsed.Kind,
		Observation:   observation,
		StateBefore:   step.StateBefore,
		StateAfter:    step.StateAfter,
		Signals:       step.Signals,
		Readout:       step.Readout,
		ChangedCells:  changedCells(step.StateBefore, step.StateAfter),
		TopWriteSlots: topSlots(step.StateAfter.WriteWeighting, tokenSignalLimit),
		TopReadSlots:  topSlots(step.StateAfter.ReadWeighting, tokenSignalLimit),
	}
	if len(logits) > 0 {
		view.PlaceLogits = logits
	}
	before := view.StateBefore.Clone()
	after := view.StateAfter.Clone()
	entry := historyEntryView{
		Index:         index,
		Kind:          parsed.Kind,
		Text:          parsed.Text,
		Normalized:    parsed.Normalized,
		Tokens:        tokenViews(parsed.Tokens),
		Steps:         []stepView{view},
		Before:        before,
		After:         after,
		ChangedCells:  changedCells(before, after),
		TopWriteSlots: append([]int(nil), view.TopWriteSlots...),
		TopReadSlots:  append([]int(nil), view.TopReadSlots...),
	}

	if parsed.Kind == InputStatement {
		s.facts[parsed.Person] = parsed.Place
		entry.Fact = &factView{
			Person:     parsed.Person,
			PersonName: people[parsed.Person].Label,
			Place:      parsed.Place,
			PlaceName:  places[parsed.Place].Label,
			Known:      true,
		}
	} else {
		if len(logits) != actionCount {
			return historyEntryView{}, errors.New("memory_babi: question produced no answer logits")
		}
		probabilities := softmax(logits)
		predicted := argmax(probabilities)
		truth := s.facts[parsed.Person]
		answer := &answerView{
			Person:        parsed.Person,
			Predicted:     predicted,
			PredictedName: places[predicted].Label,
			Confidence:    probabilities[predicted],
			Probabilities: probabilities,
			TruthKnown:    truth >= 0,
		}
		if truth >= 0 {
			answer.TruthPlace = truth
			answer.TruthName = places[truth].Label
			answer.Correct = truth == predicted
		}
		entry.Answer = answer
	}
	return entry, nil

}

// Submit parses one user statement or question and advances the persistent
// story memory token by token.
func (s *Session) Submit(text string) error {

	if s.epochs < 1 {
		return errors.New("train the model before writing a story")
	}
	if len(s.turns) >= defaultMaxTurns {
		return fmt.Errorf("story history is limited to %d turns; restart the story to continue", defaultMaxTurns)
	}
	parsed, err := ParseSentence(text)
	if err != nil {
		return err
	}
	index := len(s.turns)
	s.turns = append(s.turns, parsed)
	entry, err := s.processParsed(parsed, index)
	if err != nil {
		s.turns = s.turns[:len(s.turns)-1]
		_ = s.replay()
		return err
	}
	s.history = append(s.history, entry)
	return nil

}

func (s *Session) replay() error {
	s.ctrl.Reset()
	s.history = nil
	s.facts = make([]int, len(people))
	for i := range s.facts {
		s.facts[i] = -1
	}
	for index, parsed := range s.turns {
		entry, err := s.processParsed(parsed, index)
		if err != nil {
			return err
		}
		s.history = append(s.history, entry)
	}
	return nil
}

// Undo removes the last statement or question and rebuilds the memory state by
// deterministically replaying the remaining turns.
func (s *Session) Undo() error {
	if len(s.turns) == 0 {
		return nil
	}
	s.turns = s.turns[:len(s.turns)-1]
	return s.replay()
}

// RestartStory clears the story, known facts and memory state without changing
// the trained model.
func (s *Session) RestartStory() error {
	return s.resetStoryState()
}

func signalInfos(layout memory.SignalLayout, width, read_heads, write_heads int) []signalInfo {
	result := make([]signalInfo, 0, layout.Count)
	add := func(offset, count int, group, prefix string) {
		for i := 0; i < count; i++ {
			label := group
			if count > 1 {
				label = fmt.Sprintf("%s %d", prefix, i)
			}
			result = append(result, signalInfo{Index: offset + i, Label: label, Group: group})
		}
	}
	add(layout.WriteKey, write_heads*width, "write key", "write key")
	add(layout.WriteStrength, write_heads, "write strength", "write strength")
	add(layout.EraseVector, write_heads*width, "erase", "erase")
	add(layout.WriteVector, write_heads*width, "write value", "write value")
	add(layout.AllocGate, write_heads, "allocation gate", "allocation")
	add(layout.WriteGate, write_heads, "write gate", "write gate")
	add(layout.ReadKeys, read_heads*width, "read key", "read key")
	add(layout.ReadStrengths, read_heads, "read strength", "read strength")
	add(layout.FreeGates, read_heads, "free gate", "free gate")
	sort.SliceStable(result, func(i, j int) bool {
		return result[i].Index < result[j].Index
	})
	return result
}

func (s *Session) factsView() []factView {
	result := make([]factView, len(people))
	for index, person := range people {
		place := s.facts[index]
		entry := factView{
			Person:     index,
			PersonName: person.Label,
			Place:      place,
			Known:      place >= 0,
		}
		if place >= 0 {
			entry.PlaceName = places[place].Label
		}
		result[index] = entry
	}
	return result
}

// State builds the browser-facing view of training, story history and memory.
func (s *Session) State() SessionState {

	options := s.ctrl.Config().Memory
	layout := s.ctrl.Layout()
	training := TrainingEpisodes(s.config.Seed)
	evaluation := EvaluationEpisodes(s.config.Seed)
	max_facts := 0
	for _, episode := range training {
		if len(episode.Facts) > max_facts {
			max_facts = len(episode.Facts)
		}
	}
	return SessionState{
		Config: s.config,
		Stats: statsView{
			Epochs:        s.epochs,
			TargetEpochs:  s.config.Epochs,
			Loss:          s.loss,
			TrainAccuracy: s.trainAccuracy,
			EvalAccuracy:  s.evalAccuracy,
			Trained:       s.epochs >= s.config.Epochs,
			Nodes:         len(s.genome.Nodes),
			Connections:   len(s.genome.Connections),
			TrainEpisodes: len(training),
			EvalEpisodes:  len(evaluation),
			MaxTrainFacts: max_facts,
		},
		Memory: memoryConfigView{
			Slots:          options.MemoryLength,
			Width:          options.MemoryWidth,
			ReadHeads:      options.ReadHeads,
			WriteHeads:     1,
			Initialization: options.Initialization.String(),
			MagnitudeFloor: options.MagnitudeFloor,
			LatentCount:    s.ctrl.LatentCount(),
			LayerNorm:      s.ctrl.Config().LayerNorm,
		},
		Layout: signalLayoutView{
			Count:         layout.Count,
			WriteKey:      layout.WriteKey,
			WriteStrength: layout.WriteStrength,
			EraseVector:   layout.EraseVector,
			WriteVector:   layout.WriteVector,
			AllocGate:     layout.AllocGate,
			WriteGate:     layout.WriteGate,
			ReadKeys:      layout.ReadKeys,
			ReadStrengths: layout.ReadStrengths,
			FreeGates:     layout.FreeGates,
		},
		Signals: signalInfos(layout, memoryWidth, memoryReadHeads, 1),
		History: append([]historyEntryView{}, s.history...),
		Facts:   s.factsView(),
		People:  PersonList(),
		Places:  PlaceList(),
		Examples: []string{
			"Mary went to the kitchen.",
			"John is in the garden.",
			"Mary moved to the office.",
			"Where is Mary?",
		},
	}

}
