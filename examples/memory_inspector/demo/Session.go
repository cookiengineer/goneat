package memorydemo

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/hyperneat"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/memory/controller"
import memorycppn "github.com/cookiengineer/goneat/engine/memory/cppn"
import "github.com/cookiengineer/goneat/engine/memory/neatbridge"
import "github.com/cookiengineer/goneat/engine/neat"
import "errors"
import "fmt"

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

// NewSession builds a deterministic untrained session and its initial baseline.
func NewSession(config Config) (*Session, error) {

	if err := config.Validate(); err == nil {

		session := &Session{config: config}
		if err := session.initialize(); err == nil {

			return session, nil
		} else {
			return nil, err
		}

	} else {
		return nil, err
	}

}

func (s *Session) initialize() error {

	unit, err := memory.New(memoryOptions(s.config.Seed))
	if err == nil {

		cppn, err := newCPPN(s.config.Seed)
		if err == nil {

			projection, err := memorycppn.NewProjection(
				cppn,
				latentCount,
				unit.Layout().Count,
				memory.ProjectorOptions{Seed: s.config.Seed + 2},
				2,
				backprop.NewTrainer(backprop.NewRMSProp(0.005, 0.9, 1e-8, 0, 1), 2),
			)
			if err == nil {

				ctrl, err := controller.New(controller.Config{
					ObservationCount: observationCount,
					ActionCount:      actionCount,
					Memory:           memoryOptions(s.config.Seed),
					Projection:       projection,
					Feedback:         true,
				})
				if err == nil {

					genome := newControllerGenome(ctrl.InputCount(), ctrl.OutputCount(), s.config.Seed+1)
					trainer, err := neatbridge.NewSequenceTrainer(
						ctrl,
						genome,
						backprop.NewTrainer(backprop.NewRMSProp(0.005, 0.9, 1e-8, 0, 1), 2),
						nil,
					)
					if err == nil {

						trainer.ParameterRange = 2

						inspector, err := memory.New(memoryOptions(s.config.Seed))
						if err == nil {

							s.cppn = cppn
							s.projection = projection
							s.controller = ctrl
							s.genome = genome
							s.trainer = trainer
							s.inspector = inspector
							s.epochs = 0
							s.lastAction = nil
							return s.refreshMetrics()

						} else {
							return err
						}

					} else {
						return err
					}

				} else {
					return err
				}

			} else {
				return err
			}

		} else {
			return err
		}

	} else {
		return err
	}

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

func (s *Session) evaluateActions(network *neat.Network, observations [][]float64) ([]int, error) {

	s.controller.Reset()
	actions := make([]int, len(observations))
	for tick, observation := range observations {

		step, err := s.controller.Step(network, observation, false)
		if err == nil {

			actions[tick] = actionForOutputs(step.Outputs)
		} else {
			return nil, err
		}

	}
	return actions, nil

}

func (s *Session) refreshMetrics() error {

	network, err := neat.NewNetwork(s.genome)
	if err == nil {

		episodes := TaskEpisodes()
		total_loss := 0.0
		correct := 0
		for _, episode := range episodes {

			loss, err := s.trainer.Loss(episode.Episode.Observations, targetsFor(episode.Episode))
			if err == nil {

				total_loss += loss
				actions, err := s.evaluateActions(network, episode.Episode.Observations)
				if err == nil {

					if len(actions) > 0 && actions[len(actions)-1] == episode.Episode.Target {
						correct++
					}
				} else {
					return err
				}

			} else {
				return err
			}

		}
		s.loss = total_loss / float64(len(episodes))
		s.accuracy = float64(correct) / float64(len(episodes))
		return s.refreshBaseline()

	} else {
		return err
	}

}

func (s *Session) refreshBaseline() error {

	episodes := TaskEpisodes()
	index := s.config.TraceEpisode
	if index < 0 || index >= len(episodes) {
		index = 0
	}
	episode := episodes[index]
	network, err := neat.NewNetwork(s.genome)
	if err == nil {

		rollout, err := s.controller.Run(network, episode.Episode.Observations, controller.RunOptions{Capture: true})
		if err == nil {

			if len(rollout.Steps) != 0 {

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

			} else {
				return errors.New("memory_inspector: learned episode produced no trace steps")
			}
		} else {
			return err
		}

	} else {
		return err
	}

}

// Train runs epochs full BPTT passes and refreshes the learned baseline.
func (s *Session) Train(epochs int) error {

	if epochs >= 1 {

		if s.epochs+epochs > s.config.Epochs {
			epochs = s.config.Epochs - s.epochs
		}
		if epochs >= 1 {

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

		} else {
			return nil
		}

	} else {
		return fmt.Errorf("Session.Train: Epochs must be at least 1, got %d", epochs)
	}

}

// ResetInspector restores the inspector clone to the learned baseline.
func (s *Session) ResetInspector() error {
	if len(s.baseline.Memory) != 0 {

		s.inspectorState = s.baseline.Clone()
		s.lastAction = nil
		return nil

	} else {
		return errors.New("memory_inspector: no learned baseline")
	}

}

func (s *Session) Read(key []float64, strength float64) error {

	if err := validateVector("read key", key, memoryWidth); err == nil {

		if err := validateStrength("read strength", strength); err == nil {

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

		} else {
			return err
		}
	} else {
		return err
	}

}

// Write performs one direct content write on the inspector clone.
func (s *Session) Write(key, value []float64, strength float64, addressing string, should_overwrite bool) error {

	if err := validateVector("write key", key, memoryWidth); err == nil {

		if err := validateVector("write value", value, memoryWidth); err == nil {

			if err := validateStrength("write strength", strength); err == nil {

				if addressing == "" {
					addressing = "allocate"
				}
				if addressing == "allocate" || addressing == "content" {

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
					if should_overwrite == true {
						erase_raw = directGateOpen
					}
					for i := 0; i < layout.WriteHeads*memoryWidth; i++ {
						signals[layout.EraseVector+i] = erase_raw
					}
					signals[layout.ReadStrengths] = directGateClosed
					for i := 0; i < memoryReadHeads; i++ {
						signals[layout.FreeGates+i] = directGateClosed
					}
					return s.applyDirect("write", key, value, strength, addressing, should_overwrite, signals)

				} else {
					return fmt.Errorf("Session.Write: Write addressing must be allocate or content, got %q", addressing)
				}

			} else {
				return err
			}
		} else {
			return err
		}
	} else {
		return err
	}

}

func (s *Session) applyDirect(kind string, key, value []float64, strength float64, addressing string, should_overwrite bool, signals []float64) error {

	before := s.inspectorState.Clone()
	readout := make([]float64, s.inspector.ReadoutSize())
	if err := s.inspector.Step(&s.inspectorState, signals, readout); err == nil {

		after := s.inspectorState.Clone()
		layout := s.inspector.Layout()

		action := &actionView{
			Kind:           kind,
			Key:            append([]float64(nil), key...),
			Value:          append([]float64(nil), value...),
			Strength:       strength,
			Addressing:     addressing,
			Overwrite:      should_overwrite,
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

	} else {
		return err
	}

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
