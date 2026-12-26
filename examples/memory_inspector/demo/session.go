package memorydemo

import (
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/cookiengineer/goneat/engine/backprop"
	"github.com/cookiengineer/goneat/engine/hyperneat"
	"github.com/cookiengineer/goneat/engine/memory"
	"github.com/cookiengineer/goneat/engine/memory/controller"
	memorycppn "github.com/cookiengineer/goneat/engine/memory/cppn"
	"github.com/cookiengineer/goneat/engine/memory/neatbridge"
	"github.com/cookiengineer/goneat/engine/neat"
	"github.com/cookiengineer/goneat/engine/random"
)

const (
	defaultSeed       = int64(1)
	defaultEpochs     = 80
	defaultTraceIndex = 0
	directGateOpen    = 30.0
	directGateClosed  = -60.0
	directChangeEps   = 1e-12
	directSlotEps     = 1e-3
)

// Config controls deterministic training and the episode used as the learned
// memory baseline.
type Config struct {
	Seed         int64 `json:"seed"`
	Epochs       int   `json:"epochs"`
	TraceEpisode int   `json:"trace_episode"`
}

// DefaultConfig returns the demo's deterministic training defaults.
func DefaultConfig() Config {
	return Config{
		Seed:         defaultSeed,
		Epochs:       defaultEpochs,
		TraceEpisode: defaultTraceIndex,
	}
}

// Validate rejects configurations that cannot describe a demo run.
func (c Config) Validate() error {

	if c.Seed < 0 {
		return fmt.Errorf("config: seed must be non-negative")
	}
	if c.Epochs < 1 {
		return fmt.Errorf("config: epochs must be at least 1, got %d", c.Epochs)
	}
	if c.Epochs > 2000 {
		return fmt.Errorf("config: epochs must not exceed 2000, got %d", c.Epochs)
	}
	episodes := len(TaskEpisodes())
	if c.TraceEpisode < 0 || c.TraceEpisode >= episodes {
		return fmt.Errorf("config: trace episode %d out of range [0,%d)", c.TraceEpisode, episodes)
	}
	return nil

}

type memoryConfigView struct {
	Slots          int     `json:"slots"`
	Width          int     `json:"width"`
	ReadHeads      int     `json:"read_heads"`
	WriteHeads     int     `json:"write_heads"`
	Initialization string  `json:"initialization"`
	MagnitudeFloor float64 `json:"magnitude_floor"`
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

type statsView struct {
	Epochs       int     `json:"epochs"`
	TargetEpochs int     `json:"target_epochs"`
	Loss         float64 `json:"loss"`
	Accuracy     float64 `json:"accuracy"`
	Nodes        int     `json:"nodes"`
	Connections  int     `json:"connections"`
	CPPNNodes    int     `json:"cppn_nodes"`
	CPPNLinks    int     `json:"cppn_connections"`
	Trained      bool    `json:"trained"`
}

type traceView struct {
	Tick             int          `json:"tick"`
	Role             string       `json:"role"`
	Observation      []float64    `json:"observation"`
	InputsController []float64    `json:"inputs_controller"`
	InputsAction     []float64    `json:"inputs_action"`
	Latent           []float64    `json:"latent"`
	Signals          []float64    `json:"signals"`
	Readout          []float64    `json:"readout"`
	Outputs          []float64    `json:"outputs"`
	Action           int          `json:"action"`
	StateBefore      memory.State `json:"state_before"`
	StateAfter       memory.State `json:"state_after"`
	Graph            GraphView    `json:"graph"`
}

type cellChange struct {
	Slot   int     `json:"slot"`
	Dim    int     `json:"dim"`
	Before float64 `json:"before"`
	After  float64 `json:"after"`
	Delta  float64 `json:"delta"`
}

type actionView struct {
	Kind           string       `json:"kind"`
	Key            []float64    `json:"key"`
	Value          []float64    `json:"value,omitempty"`
	Strength       float64      `json:"strength"`
	Addressing     string       `json:"addressing,omitempty"`
	Overwrite      bool         `json:"overwrite,omitempty"`
	Signals        []float64    `json:"signals"`
	Readout        []float64    `json:"readout"`
	Before         memory.State `json:"before"`
	After          memory.State `json:"after"`
	ChangedCells   []cellChange `json:"changed_cells"`
	WrittenSlots   []int        `json:"written_slots,omitempty"`
	ReadSlots      []int        `json:"read_slots,omitempty"`
	EffectiveWrite float64      `json:"effective_write_gate"`
	EffectiveAlloc float64      `json:"effective_alloc_gate"`
	EffectiveRead  float64      `json:"effective_read_strength"`
	EffectiveErase float64      `json:"effective_erase"`
}

type inspectorView struct {
	State      memory.State `json:"state"`
	LastAction *actionView  `json:"last_action,omitempty"`
}

type projectionView struct {
	InputCount  int         `json:"input_count"`
	OutputCount int         `json:"output_count"`
	Weights     [][]float64 `json:"weights"`
}

type taskEpisodeView struct {
	Index  int    `json:"index"`
	Label  string `json:"label"`
	WriteA string `json:"write_a"`
	WriteB string `json:"write_b"`
	Query  string `json:"query"`
	Target string `json:"target"`
}

// SessionState is the complete JSON document consumed by the browser.
type SessionState struct {
	Config     Config            `json:"config"`
	Stats      statsView         `json:"stats"`
	TraceIndex int               `json:"trace_index"`
	Trace      []traceView       `json:"trace"`
	Inspector  inspectorView     `json:"inspector"`
	Graph      GraphView         `json:"graph"`
	CPPN       GraphView         `json:"cppn_graph"`
	Projection projectionView    `json:"projection"`
	Memory     memoryConfigView  `json:"memory"`
	Layout     signalLayoutView  `json:"layout"`
	Signals    []signalInfo      `json:"signals"`
	Episodes   []taskEpisodeView `json:"episodes"`
	Keys       []TaskKey         `json:"keys"`
	Values     []TaskValue       `json:"values"`
}

// Session owns one deterministic training run, its learned baseline snapshot,
// and an inspector clone that manual read/write operations modify.
type Session struct {
	config         Config
	cppn           *hyperneat.CPPN
	projection     *memorycppn.Projection
	controller     *controller.Controller
	genome         *neat.Genome
	trainer        *neatbridge.SequenceTrainer
	inspector      *memory.Unit
	epochs         int
	loss           float64
	accuracy       float64
	baseline       memory.State
	baselineTick   int
	traceEpisode   TaskEpisode
	trace          []TraceView
	inspectorState memory.State
	lastAction     *actionView
}

type TraceView = traceView

// NewSession builds a deterministic untrained session and its initial baseline.
func NewSession(config Config) (*Session, error) {

	if err := config.Validate(); err != nil {
		return nil, err
	}
	session := &Session{config: config}
	if err := session.initialize(); err != nil {
		return nil, err
	}
	return session, nil

}

func memoryOptions(seed int64) memory.Options {
	options := memory.ADNCOptions(memorySlots, memoryWidth, memoryReadHeads, seed+5)
	options.MagnitudeFloor = 1e-3
	return options
}

func newCPPN(seed int64) (*hyperneat.CPPN, error) {
	options := neat.DefaultOptions(hyperneat.CPPNInputs2D, 1)
	options.Seed = seed
	options.OutputActivation = neat.ActivationTanh
	options.InitialWeightStdDev = 0.6
	tracker := neat.NewInnovationTracker(hyperneat.CPPNInputs2D, 1)
	return hyperneat.NewCPPN(neat.NewSeededGenome(options, tracker, random.New(seed)))
}

func newControllerGenome(input_count, output_count int, seed int64) *neat.Genome {
	options := neat.DefaultOptions(input_count, output_count)
	options.Seed = seed
	options.OutputActivation = neat.ActivationLinear
	options.InitialWeightStdDev = 0.2
	tracker := neat.NewInnovationTracker(input_count, output_count)
	return neat.NewSeededGenome(options, tracker, random.New(seed))
}

func (s *Session) initialize() error {

	unit, err := memory.New(memoryOptions(s.config.Seed))
	if err != nil {
		return err
	}
	cppn, err := newCPPN(s.config.Seed)
	if err != nil {
		return err
	}
	projection, err := memorycppn.NewProjection(
		cppn,
		latentCount,
		unit.Layout().Count,
		memory.ProjectorOptions{Seed: s.config.Seed + 2},
		2,
		backprop.NewTrainer(backprop.NewRMSProp(0.005, 0.9, 1e-8, 0, 1), 2),
	)
	if err != nil {
		return err
	}
	ctrl, err := controller.New(controller.Config{
		ObservationCount: observationCount,
		ActionCount:      actionCount,
		Memory:           memoryOptions(s.config.Seed),
		Projection:       projection,
		Feedback:         true,
	})
	if err != nil {
		return err
	}
	genome := newControllerGenome(ctrl.InputCount(), ctrl.OutputCount(), s.config.Seed+1)
	trainer, err := neatbridge.NewSequenceTrainer(
		ctrl,
		genome,
		backprop.NewTrainer(backprop.NewRMSProp(0.005, 0.9, 1e-8, 0, 1), 2),
		nil,
	)
	if err != nil {
		return err
	}
	trainer.ParameterRange = 2

	inspector, err := memory.New(memoryOptions(s.config.Seed))
	if err != nil {
		return err
	}

	s.cppn = cppn
	s.projection = projection
	s.controller = ctrl
	s.genome = genome
	s.trainer = trainer
	s.inspector = inspector
	s.epochs = 0
	s.lastAction = nil
	return s.refreshMetrics()

}

// Reset restores the deterministic untrained model and clears manual changes.
func (s *Session) Reset() error {
	s.lastAction = nil
	return s.initialize()
}

// Config returns the immutable session configuration.
func (s *Session) Config() Config { return s.config }

// Baseline returns a copy of the learned final memory state used by the inspector.
func (s *Session) Baseline() memory.State { return s.baseline.Clone() }

func actionForOutputs(outputs []float64) int {
	best := 0
	for i := 1; i < actionCount; i++ {
		if outputs[i] > outputs[best] {
			best = i
		}
	}
	return best
}

func (s *Session) evaluateActions(network *neat.Network, observations [][]float64) ([]int, error) {
	s.controller.Reset()
	actions := make([]int, len(observations))
	for tick, observation := range observations {
		step, err := s.controller.Step(network, observation, false)
		if err != nil {
			return nil, err
		}
		actions[tick] = actionForOutputs(step.Outputs)
	}
	return actions, nil
}

func (s *Session) refreshMetrics() error {

	network, err := neat.NewNetwork(s.genome)
	if err != nil {
		return err
	}
	episodes := TaskEpisodes()
	total_loss := 0.0
	correct := 0
	for _, episode := range episodes {
		loss, err := s.trainer.Loss(episode.Episode.Observations, targetsFor(episode.Episode))
		if err != nil {
			return err
		}
		total_loss += loss
		actions, err := s.evaluateActions(network, episode.Episode.Observations)
		if err != nil {
			return err
		}
		if len(actions) > 0 && actions[len(actions)-1] == episode.Episode.Target {
			correct++
		}
	}
	s.loss = total_loss / float64(len(episodes))
	s.accuracy = float64(correct) / float64(len(episodes))
	return s.refreshBaseline()

}

func (s *Session) refreshBaseline() error {

	episodes := TaskEpisodes()
	index := s.config.TraceEpisode
	if index < 0 || index >= len(episodes) {
		index = 0
	}
	episode := episodes[index]
	network, err := neat.NewNetwork(s.genome)
	if err != nil {
		return err
	}
	rollout, err := s.controller.Run(network, episode.Episode.Observations, controller.RunOptions{Capture: true})
	if err != nil {
		return err
	}
	if len(rollout.Steps) == 0 {
		return errors.New("memory_inspector: learned episode produced no trace steps")
	}

	input_labels := controllerInputLabels()
	output_labels := controllerOutputLabels()
	views := make([]TraceView, 0, len(rollout.Steps))
	for _, step := range rollout.Steps {
		role := traceRole(episode, step.Tick)
		views = append(views, TraceView{
			Tick:             step.Tick,
			Role:             role,
			Observation:      step.Observation,
			InputsController: step.InputsController,
			InputsAction:     step.InputsAction,
			Latent:           step.Latent,
			Signals:          step.Signals,
			Readout:          step.Readout,
			Outputs:          step.Outputs,
			Action:           actionForOutputs(step.Outputs),
			StateBefore:      step.StateBefore,
			StateAfter:       step.StateAfter,
			Graph:            BuildGraphView(s.genome, step.InputsAction, input_labels, output_labels),
		})
	}
	last := rollout.Steps[len(rollout.Steps)-1]
	s.baseline = last.StateAfter.Clone()
	s.baselineTick = last.Tick
	s.traceEpisode = episode
	s.trace = views
	s.inspectorState = s.baseline.Clone()
	s.lastAction = nil
	return nil

}

func traceRole(episode TaskEpisode, tick int) string {

	switch tick {
	case episode.WriteA:
		return "Write " + episode.KeyA.Name + " = " + episode.ValueA.Label
	case episode.WriteB:
		return "Write " + episode.KeyB.Name + " = " + episode.ValueB.Label
	case episode.Read:
		return "Query " + episode.Query.Name + " (expect " + episode.Target.Label + ")"
	default:
		return "Idle tick"
	}

}

// Train runs epochs full BPTT passes and refreshes the learned baseline.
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
	episodes := TaskEpisodes()
	for epoch := 0; epoch < epochs; epoch++ {
		for _, episode := range episodes {
			if _, err := s.trainer.TrainEpisode(episode.Episode.Observations, targetsFor(episode.Episode)); err != nil {
				return err
			}
		}
		s.epochs++
	}
	return s.refreshMetrics()

}

// ResetInspector restores the inspector clone to the learned baseline.
func (s *Session) ResetInspector() error {
	if len(s.baseline.Memory) == 0 {
		return errors.New("memory_inspector: no learned baseline")
	}
	s.inspectorState = s.baseline.Clone()
	s.lastAction = nil
	return nil
}

func validateVector(name string, values []float64, expected int) error {
	if len(values) != expected {
		return fmt.Errorf("%s has %d values, want %d", name, len(values), expected)
	}
	for _, value := range values {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return fmt.Errorf("%s contains a non-finite value", name)
		}
	}
	return nil
}

func validateStrength(name string, strength float64) error {
	if math.IsNaN(strength) || math.IsInf(strength, 0) {
		return fmt.Errorf("%s must be finite", name)
	}
	if strength < -10 || strength > 20 {
		return fmt.Errorf("%s %g out of supported range [-10,20]", name, strength)
	}
	return nil
}

// Read performs one direct content read on the inspector clone. The write gate
// is forced closed so memory cells stay unchanged.
func (s *Session) Read(key []float64, strength float64) error {

	if err := validateVector("read key", key, memoryWidth); err != nil {
		return err
	}
	if err := validateStrength("read strength", strength); err != nil {
		return err
	}
	layout := s.inspector.Layout()
	signals := make([]float64, layout.Count)
	for i := 0; i < memoryWidth; i++ {
		signals[layout.ReadKeys+i] = key[i]
	}
	signals[layout.ReadStrengths] = strength
	signals[layout.WriteGate] = directGateClosed
	for i := 0; i < layout.WriteHeads; i++ {
		signals[layout.WriteStrength+i] = directGateClosed
		signals[layout.AllocGate+i] = directGateClosed
		signals[layout.FreeGates+i] = directGateClosed
	}
	for i := 0; i < layout.WriteHeads*memoryWidth; i++ {
		signals[layout.EraseVector+i] = directGateClosed
	}
	return s.applyDirect("read", key, nil, strength, "", false, signals)

}

// Write performs one direct content write on the inspector clone.
func (s *Session) Write(key, value []float64, strength float64, addressing string, overwrite bool) error {

	if err := validateVector("write key", key, memoryWidth); err != nil {
		return err
	}
	if err := validateVector("write value", value, memoryWidth); err != nil {
		return err
	}
	if err := validateStrength("write strength", strength); err != nil {
		return err
	}
	if addressing == "" {
		addressing = "allocate"
	}
	if addressing != "allocate" && addressing != "content" {
		return fmt.Errorf("write addressing must be allocate or content, got %q", addressing)
	}
	layout := s.inspector.Layout()
	signals := make([]float64, layout.Count)
	for i := 0; i < memoryWidth; i++ {
		signals[layout.WriteKey+i] = key[i]
		signals[layout.WriteVector+i] = value[i]
	}
	signals[layout.WriteStrength] = strength
	signals[layout.WriteGate] = directGateOpen
	if addressing == "allocate" {
		signals[layout.AllocGate] = directGateOpen
	} else {
		signals[layout.AllocGate] = directGateClosed
	}
	erase_raw := directGateClosed
	if overwrite == true {
		erase_raw = directGateOpen
	}
	for i := 0; i < layout.WriteHeads*memoryWidth; i++ {
		signals[layout.EraseVector+i] = erase_raw
	}
	signals[layout.ReadStrengths] = directGateClosed
	for i := 0; i < memoryReadHeads; i++ {
		signals[layout.FreeGates+i] = directGateClosed
	}
	return s.applyDirect("write", key, value, strength, addressing, overwrite, signals)

}

func (s *Session) applyDirect(kind string, key, value []float64, strength float64, addressing string, overwrite bool, signals []float64) error {

	before := s.inspectorState.Clone()
	readout := make([]float64, s.inspector.ReadoutSize())
	if err := s.inspector.Step(&s.inspectorState, signals, readout); err != nil {
		return err
	}
	after := s.inspectorState.Clone()
	layout := s.inspector.Layout()

	action := &actionView{
		Kind:           kind,
		Key:            append([]float64(nil), key...),
		Value:          append([]float64(nil), value...),
		Strength:       strength,
		Addressing:     addressing,
		Overwrite:      overwrite,
		Signals:        append([]float64(nil), signals...),
		Readout:        append([]float64(nil), readout...),
		Before:         before,
		After:          after,
		ChangedCells:   changedCells(before, after),
		EffectiveWrite: sigmoid(signals[layout.WriteGate]),
		EffectiveAlloc: sigmoid(signals[layout.AllocGate]),
		EffectiveRead:  oneplus(signals[layout.ReadStrengths]),
	}
	erase_raw := signals[layout.EraseVector]
	action.EffectiveErase = sigmoid(erase_raw)
	if kind == "write" {
		action.WrittenSlots = activeSlots(after.WriteWeighting, memorySlots)
	} else {
		action.ReadSlots = activeSlots(after.ReadWeighting, memorySlots)
	}
	s.lastAction = action
	return nil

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
			if math.Abs(delta) > directChangeEps {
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

func activeSlots(weighting []float64, slots int) []int {

	type slotWeight struct {
		slot   int
		weight float64
	}
	items := make([]slotWeight, 0, slots)
	best := 0
	for slot := 0; slot < slots && slot < len(weighting); slot++ {
		items = append(items, slotWeight{slot: slot, weight: weighting[slot]})
		if weighting[slot] > weighting[best] {
			best = slot
		}
	}
	if len(items) == 0 {
		return nil
	}
	sort.SliceStable(items, func(i, j int) bool {
		if items[i].weight != items[j].weight {
			return items[i].weight > items[j].weight
		}
		return items[i].slot < items[j].slot
	})
	result := make([]int, 0, 3)
	for _, item := range items {
		if item.weight < directSlotEps {
			break
		}
		result = append(result, item.slot)
		if len(result) == 3 {
			break
		}
	}
	if len(result) == 0 {
		result = append(result, items[0].slot)
	}
	sort.Ints(result)
	return result

}

func sigmoid(value float64) float64 {
	if value >= 0 {
		z := math.Exp(-value)
		return 1 / (1 + z)
	}
	z := math.Exp(value)
	return z / (1 + z)
}

func softplus(value float64) float64 {
	if value > 0 {
		return value + math.Log1p(math.Exp(-value))
	}
	return math.Log1p(math.Exp(value))
}

func oneplus(value float64) float64 {
	return 1 + softplus(value)
}

func controllerInputLabels() []string {

	labels := []string{"is write", "key.x", "key.y", "value", "is query", "query.x", "query.y"}
	for i := 0; i < memoryWidth; i++ {
		labels = append(labels, fmt.Sprintf("prev read %d", i))
	}
	for i := 0; i < latentCount; i++ {
		labels = append(labels, fmt.Sprintf("prev latent %d", i))
	}
	for i := 0; i < memoryWidth; i++ {
		labels = append(labels, fmt.Sprintf("read %d", i))
	}
	for i := 0; i < latentCount; i++ {
		labels = append(labels, fmt.Sprintf("latent %d", i))
	}
	return labels

}

func controllerOutputLabels() []string {

	labels := []string{"value -1", "value +1"}
	for i := 0; i < latentCount; i++ {
		labels = append(labels, fmt.Sprintf("latent %d", i))
	}
	return labels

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

func episodeViews() []taskEpisodeView {

	episodes := TaskEpisodes()
	result := make([]taskEpisodeView, 0, len(episodes))
	for index, episode := range episodes {
		result = append(result, taskEpisodeView{
			Index:  index,
			Label:  episode.Episode.Label,
			WriteA: episode.KeyA.Name + " = " + episode.ValueA.Label,
			WriteB: episode.KeyB.Name + " = " + episode.ValueB.Label,
			Query:  episode.Query.Name,
			Target: episode.Target.Label,
		})
	}
	return result

}

// State builds the JSON-friendly view of training, trace, graphs and memory.
func (s *Session) State() SessionState {

	options := s.inspector.Options()
	layout := s.inspector.Layout()
	projection_weights := make([][]float64, s.projection.OutputCount)
	for out := 0; out < s.projection.OutputCount; out++ {
		row := make([]float64, s.projection.InputCount)
		copy(row, s.projection.Projector.Weights[out*s.projection.InputCount:(out+1)*s.projection.InputCount])
		projection_weights[out] = row
	}
	graph := GraphView{}
	if len(s.trace) > 0 {
		graph = s.trace[s.baselineTick].Graph
	}

	cppn_inputs := make([]float64, s.cppn.InputCount())
	cppn_graph := BuildGraphView(
		s.cppn.Genome(),
		cppn_inputs,
		[]string{"src.x", "src.y", "tgt.x", "tgt.y"},
		[]string{"weight"},
	)

	inspector := inspectorView{State: s.inspectorState.Clone()}
	if s.lastAction != nil {
		copy_action := *s.lastAction
		inspector.LastAction = &copy_action
	}

	return SessionState{
		Config: s.config,
		Stats: statsView{
			Epochs:       s.epochs,
			TargetEpochs: s.config.Epochs,
			Loss:         s.loss,
			Accuracy:     s.accuracy,
			Nodes:        len(s.genome.Nodes),
			Connections:  enabledConnectionCount(s.genome),
			CPPNNodes:    len(s.cppn.Genome().Nodes),
			CPPNLinks:    enabledConnectionCount(s.cppn.Genome()),
			Trained:      s.epochs >= s.config.Epochs,
		},
		TraceIndex: s.config.TraceEpisode,
		Trace:      s.trace,
		Inspector:  inspector,
		Graph:      graph,
		CPPN:       cppn_graph,
		Projection: projectionView{
			InputCount:  s.projection.InputCount,
			OutputCount: s.projection.OutputCount,
			Weights:     projection_weights,
		},
		Memory: memoryConfigView{
			Slots:          options.MemoryLength,
			Width:          options.MemoryWidth,
			ReadHeads:      options.ReadHeads,
			WriteHeads:     1,
			Initialization: options.Initialization.String(),
			MagnitudeFloor: options.MagnitudeFloor,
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
		Signals:  signalInfos(layout, memoryWidth, memoryReadHeads, 1),
		Episodes: episodeViews(),
		Keys:     TaskKeyList(),
		Values:   TaskValueList(),
	}

}

func enabledConnectionCount(genome *neat.Genome) int {
	count := 0
	for _, connection := range genome.Connections {
		if connection.Enabled == true {
			count++
		}
	}
	return count
}
