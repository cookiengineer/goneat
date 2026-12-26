package memorybabi

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/memory"
import "github.com/cookiengineer/goneat/engine/memory/controller"
import "github.com/cookiengineer/goneat/engine/memory/neatbridge"
import "github.com/cookiengineer/goneat/engine/neat"
import "encoding/json"
import "errors"
import "fmt"
import "os"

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

// Checkpoint captures the current trained parameters.
func (s *Session) Checkpoint() (Checkpoint, error) {

	projector, ok := s.ctrl.Projection().(*memory.Projector)
	if ok != false {

		checkpoint := Checkpoint{
			Version:           checkpointVersion,
			Seed:              s.config.Seed,
			Epochs:            s.epochs,
			Loss:              s.loss,
			TrainAccuracy:     s.trainAccuracy,
			EvalAccuracy:      s.evalAccuracy,
			ConnectionWeights: make([]float64, len(s.genome.Connections)),
			ProjectorWeights:  append([]float64(nil), projector.Weights...),
			ProjectorBias:     append([]float64(nil), projector.Bias...),
		}
		for index, connection := range s.genome.Connections {
			checkpoint.ConnectionWeights[index] = connection.Weight
		}
		if projector.UseLayerNorm == true {

			checkpoint.ProjectorScale = append([]float64(nil), projector.Scale...)
			checkpoint.ProjectorBeta = append([]float64(nil), projector.Beta...)

		}
		return checkpoint, nil

	} else {
		return Checkpoint{}, errors.New("memory_babi: checkpoint requires a dense projector")
	}

}

// ApplyCheckpoint validates a checkpoint against the deterministic topology and
// loads its parameters and recorded metrics.
func (s *Session) ApplyCheckpoint(checkpoint Checkpoint) error {

	if checkpoint.Version == checkpointVersion {

		if checkpoint.Seed == s.config.Seed {

			if len(checkpoint.ConnectionWeights) == len(s.genome.Connections) {

				projector, ok := s.ctrl.Projection().(*memory.Projector)
				if ok != false {

					if len(checkpoint.ProjectorWeights) == len(projector.Weights) &&
						len(checkpoint.ProjectorBias) == len(projector.Bias) {

						for index, weight := range checkpoint.ConnectionWeights {
							if finite(weight) == true {

								s.genome.Connections[index].Weight = weight
							} else {
								return fmt.Errorf("Session.ApplyCheckpoint: Non-finite connection weight at index %d", index)
							}

						}
						copy(projector.Weights, checkpoint.ProjectorWeights)
						copy(projector.Bias, checkpoint.ProjectorBias)
						if projector.UseLayerNorm == true {
							if len(checkpoint.ProjectorScale) == len(projector.Scale) &&
								len(checkpoint.ProjectorBeta) == len(projector.Beta) {

								copy(projector.Scale, checkpoint.ProjectorScale)
								copy(projector.Beta, checkpoint.ProjectorBeta)

							} else {
								return errors.New("memory_babi: checkpoint layer norm dimensions do not match")
							}

						}
						if finite(checkpoint.Loss) == true {

							s.epochs = checkpoint.Epochs
							s.loss = checkpoint.Loss
							s.trainAccuracy = checkpoint.TrainAccuracy
							s.evalAccuracy = checkpoint.EvalAccuracy
							return s.resetStoryState()

						} else {
							return errors.New("memory_babi: non-finite checkpoint loss")
						}

					} else {
						return errors.New("memory_babi: checkpoint projector dimensions do not match")
					}
				} else {
					return errors.New("memory_babi: checkpoint requires a dense projector")
				}

			} else {
				return fmt.Errorf("Session.ApplyCheckpoint: Checkpoint has %d connection weights, want %d", len(checkpoint.ConnectionWeights), len(s.genome.Connections))
			}
		} else {
			return fmt.Errorf("Session.ApplyCheckpoint: Checkpoint seed %d does not match config seed %d", checkpoint.Seed, s.config.Seed)
		}
	} else {
		return fmt.Errorf("Session.ApplyCheckpoint: Unsupported checkpoint version %d", checkpoint.Version)
	}

}

// SaveCheckpoint writes a checkpoint as indented JSON.
func (s *Session) SaveCheckpoint(path string) error {

	checkpoint, err := s.Checkpoint()
	if err == nil {

		payload, err := json.MarshalIndent(checkpoint, "", "\t")
		if err == nil {

			payload = append(payload, '\n')
			return os.WriteFile(path, payload, 0o644)

		} else {
			return err
		}

	} else {
		return err
	}

}

// NewSession creates a deterministic untrained session.
func NewSession(config Config) (*Session, error) {
	if err := config.Validate(); err == nil {

		session := &Session{config: config}
		if err := session.initialize(); err == nil {

			if config.Pretrained == true {
				if err := applyEmbeddedCheckpoint(session); err != nil {
					return nil, err
				}
			}
			return session, nil

		} else {
			return nil, err
		}

	} else {
		return nil, err
	}

}

func (s *Session) initialize() error {

	memory_config := memoryOptions(s.config.Seed)
	unit, err := memory.New(memory_config)
	if err == nil {

		projector, err := memory.NewProjector(latentCount, unit.Layout().Count, memory.ProjectorOptions{
			Seed:      s.config.Seed + 2,
			LayerNorm: true,
		})
		if err == nil {

			ctrl, err := controller.New(controller.Config{
				ObservationCount: ObservationCount,
				ActionCount:      actionCount,
				Memory:           memory_config,
				Projection:       projector,
				LayerNorm:        true,
				Feedback:         true,
			})
			if err == nil {

				genome := newControllerGenome(ctrl.InputCount(), ctrl.OutputCount(), hiddenCount, s.config.Seed+1)
				network, err := neat.NewNetwork(genome)
				if err == nil {

					trainer, err := neatbridge.NewSequenceTrainer(
						ctrl,
						genome,
						backprop.NewTrainer(backprop.NewRMSProp(0.003, 0.9, 1e-8, 0, 1), 2),
						backprop.NewRMSProp(0.003, 0.9, 1e-8, 0, 1),
					)
					if err == nil {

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
	if err := s.initialize(); err == nil {

		return s.resetStoryState()
	} else {
		return err
	}

}

func (s *Session) evaluateAccuracy(episodes []Episode) (float64, error) {
	if len(episodes) != 0 {

		correct := 0
		for _, episode := range episodes {

			rollout, err := s.ctrl.Run(s.network, episode.Observations, controller.RunOptions{Capture: true})
			if err == nil {

				if len(rollout.Steps) == len(episode.Observations) {

					last := rollout.Steps[len(rollout.Steps)-1]
					if argmax(last.Outputs[:actionCount]) == episode.TargetPlace {
						correct++
					}

				} else {
					return 0, errors.New("memory_babi: rollout length mismatch")
				}
			} else {
				return 0, err
			}

		}
		s.ctrl.Reset()
		return float64(correct) / float64(len(episodes)), nil

	} else {
		return 0, nil
	}

}

func (s *Session) refreshMetrics() error {

	training := TrainingEpisodes(s.config.Seed)
	evaluation := EvaluationEpisodes(s.config.Seed)
	total_loss := 0.0
	for _, episode := range training {

		loss, err := s.trainer.Loss(episode.Observations, episode.Targets)
		if err == nil {

			total_loss += loss
		} else {
			return err
		}

	}
	if len(training) > 0 {
		s.loss = total_loss / float64(len(training))
	}
	train_accuracy, err := s.evaluateAccuracy(training)
	if err == nil {

		eval_accuracy, err := s.evaluateAccuracy(evaluation)
		if err == nil {

			s.trainAccuracy = train_accuracy
			s.evalAccuracy = eval_accuracy
			return s.resetStoryState()

		} else {
			return err
		}

	} else {
		return err
	}

}

// Train runs sequence BPTT epochs on the mini bAbI training set. Training
// always clears the interactive story because memory contents belong to the
// previous model.
func (s *Session) Train(epochs int) error {

	if epochs >= 1 {

		if s.epochs+epochs > s.config.Epochs {
			epochs = s.config.Epochs - s.epochs
		}
		if epochs >= 1 {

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

		} else {
			return nil
		}

	} else {
		return fmt.Errorf("Session.Train: Epochs must be at least 1, got %d", epochs)
	}

}

func (s *Session) processParsed(parsed ParsedInput, index int) (historyEntryView, error) {

	observation := StatementObservation(Fact{Person: parsed.Person, Place: parsed.Place})
	if parsed.Kind == InputQuestion {
		observation = QuestionObservation(parsed.Person)
	}
	step, err := s.ctrl.Step(s.network, observation, true)
	if err == nil {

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
			if len(logits) == actionCount {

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

			} else {
				return historyEntryView{}, errors.New("memory_babi: question produced no answer logits")
			}

		}
		return entry, nil

	} else {
		return historyEntryView{}, err
	}

}

// Submit parses one user statement or question and advances the persistent
// story memory token by token.
func (s *Session) Submit(text string) error {

	if s.epochs >= 1 {

		if len(s.turns) < defaultMaxTurns {

			parsed, err := ParseSentence(text)
			if err == nil {

				index := len(s.turns)
				s.turns = append(s.turns, parsed)
				entry, err := s.processParsed(parsed, index)
				if err == nil {

					s.history = append(s.history, entry)
					return nil

				} else {

					s.turns = s.turns[:len(s.turns)-1]
					_ = s.replay()
					return err

				}

			} else {
				return err
			}

		} else {
			return fmt.Errorf("Session.Submit: Story history is limited to %d turns; restart the story to continue", defaultMaxTurns)
		}
	} else {
		return errors.New("train the model before writing a story")
	}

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
		if err == nil {

			s.history = append(s.history, entry)
		} else {
			return err
		}

	}
	return nil

}

// Undo removes the last statement or question and rebuilds the memory state by
// deterministically replaying the remaining turns.
func (s *Session) Undo() error {
	if len(s.turns) != 0 {

		s.turns = s.turns[:len(s.turns)-1]
		return s.replay()

	} else

	// RestartStory clears the story, known facts and memory state without changing
	// the trained model.
	{
		return nil
	}

}

func (s *Session) RestartStory() error {
	return s.resetStoryState()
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
