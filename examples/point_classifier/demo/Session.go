package pointclassifier

import "github.com/cookiengineer/goneat/engine/backprop"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "errors"
import "fmt"
import "math"

// Session holds the evolving classifier population, dataset, champion, and
// per-genome backprop state for one demo instance.
type Session struct {
	config       Config
	rng          *random.Rand
	population   *neat.Population
	trainers     map[int]*backprop.Trainer
	points       []Point
	testPoints   []Point
	dataset      string
	champion     *neat.Genome
	fitness      float64
	loss         float64
	accuracy     float64
	testAccuracy float64
	hasTest      bool
	generation   int
	species      int
}

// NewSession creates a deterministic classifier demo session.
func NewSession(config Config) (*Session, error) {

	if err := config.Validate(); err == nil {

		session := &Session{
			config:   config,
			rng:      random.New(config.Seed),
			trainers: make(map[int]*backprop.Trainer),
			dataset:  DatasetCustom,
		}
		if err := session.initPopulation(); err == nil {

			if err := session.SetPreset(DatasetCircle, DefaultPresetPoints); err == nil {

				return session, nil
			} else {
				return nil, err
			}
		} else {
			return nil, err
		}

	} else {
		return nil, err
	}

}

// Config returns the immutable session configuration.
func (s *Session) Config() Config { return s.config }

func (s *Session) initPopulation() error {

	options := neat.DefaultOptions(2, 1)
	options.Seed = s.config.Seed
	options.PopulationSize = s.config.PopulationSize
	options.AddLinkRate = s.config.AddLinkRate
	options.AddNodeRate = s.config.AddNodeRate
	options.SurvivalRate = s.config.SurvivalRate
	options.InitialWeightStdDev = s.config.InitialWeightStdDev
	options.OutputActivation = neat.ActivationSigmoid
	options.ActivationOptions = []neat.ActivationType{
		neat.ActivationSigmoid,
		neat.ActivationTanh,
		neat.ActivationReLU,
		neat.ActivationGaussian,
		neat.ActivationSin,
		neat.ActivationCos,
		neat.ActivationAbs,
		neat.ActivationMult,
		neat.ActivationAdd,
	}
	options.Phases = neat.PhaseOptions{
		Enabled: false,
		Mode:    neat.PhaseDefault,
	}
	population, err := neat.NewPopulation(options)
	if err == nil {

		s.population = population
		s.trainers = make(map[int]*backprop.Trainer)
		s.generation = 0
		s.species = 0
		if len(population.Genomes()) > 0 {
			s.champion = population.Genomes()[0].Clone()
		}
		return nil

	} else {
		return err
	}

}

// ResetPopulation restarts evolution with the current configuration while
// keeping the current points.
func (s *Session) ResetPopulation() error {

	s.rng = random.New(s.config.Seed)
	if err := s.initPopulation(); err == nil {

		return s.refreshMetrics()
	} else {
		return err
	}

}

// SetConfig updates the live optimization parameters. Changes to population
// or topology-generation settings reset the population while preserving data.
func (s *Session) SetConfig(config Config) error {

	if err := config.Validate(); err == nil {

		previous := s.config
		needs_reset := previous.PopulationSize != config.PopulationSize ||
			previous.Seed != config.Seed ||
			previous.AddLinkRate != config.AddLinkRate ||
			previous.AddNodeRate != config.AddNodeRate ||
			previous.SurvivalRate != config.SurvivalRate ||
			previous.InitialWeightStdDev != config.InitialWeightStdDev
		optimizer_changed := previous.WeightDecay != config.WeightDecay ||
			previous.GradientClip != config.GradientClip ||
			previous.WeightRange != config.WeightRange
		s.config = config
		if needs_reset != true {

			if optimizer_changed == true {
				s.trainers = make(map[int]*backprop.Trainer)
			}
			for _, trainer := range s.trainers {
				trainer.SetRate(config.LearningRate)
			}
			return s.refreshMetrics()

		} else {
			return s.ResetPopulation()
		}

	} else {
		return err
	}

}

// SetPreset loads a deterministic preset dataset and resets test points.
func (s *Session) SetPreset(kind string, count int) error {

	if kind != DatasetCustom {

		all, err := GeneratePreset(kind, count, s.config.Seed)
		if err == nil {

			s.points, s.testPoints = splitTrainTest(all, 0.75)
			s.dataset = kind
			return s.refreshMetrics()

		} else {
			return err
		}

	} else {

		s.points = nil
		s.testPoints = nil
		s.dataset = DatasetCustom
		return s.refreshMetrics()

	}

}

// AddPoint appends a custom training point in normalized space.
func (s *Session) AddPoint(x, y, label float64) error {

	if math.IsNaN(x) != true && math.IsNaN(y) != true && math.IsInf(x, 0) != true && math.IsInf(y, 0) != true {

		if label == 0 || label == 1 {

			s.points = append(s.points, Point{X: clampPoint(x), Y: clampPoint(y), Label: label})
			s.testPoints = nil
			s.dataset = DatasetCustom
			return s.refreshMetrics()

		} else {
			return fmt.Errorf("Session.AddPoint: Label must be 0 or 1, got %v", label)
		}
	} else {
		return errors.New("Session.AddPoint: coordinates must be finite")
	}

}

// ClearPoints removes all training and test points.
func (s *Session) ClearPoints() error {

	s.points = nil
	s.testPoints = nil
	s.dataset = DatasetCustom
	return s.refreshMetrics()

}

func (s *Session) trainerFor(genome *neat.Genome) *backprop.Trainer {

	if trainer, ok := s.trainers[genome.ID]; ok != true {

		optimizer := backprop.NewRMSProp(
			s.config.LearningRate,
			0.9,
			1e-8,
			s.config.WeightDecay,
			s.config.GradientClip,
		)
		trainer := backprop.NewTrainer(optimizer, s.config.WeightRange)
		s.trainers[genome.ID] = trainer
		return trainer

	} else {
		return trainer
	}

}

func (s *Session) trainGenome(genome *neat.Genome, steps int) error {

	if steps > 0 && len(s.points) != 0 {

		network, err := neat.NewNetwork(genome)
		if err == nil {

			trainer := s.trainerFor(genome)
			loss := backprop.CrossEntropyLoss{}
			for step := 0; step < steps; step++ {

				point := s.points[s.rng.Intn(len(s.points))]
				if _, err := trainer.Learn(genome, network, []float64{point.X, point.Y}, []float64{point.Label}, loss); err != nil {
					return err
				}

			}
			return nil

		} else {
			return err
		}

	} else {
		return nil
	}

}

func (s *Session) trainPopulation(steps int) error {

	if steps > 0 && len(s.points) != 0 {

		for _, genome := range s.population.Genomes() {
			if err := s.trainGenome(genome, steps); err != nil {
				return err
			}
		}
		return nil

	} else {
		return nil
	}

}

func (s *Session) scoreGenome(genome *neat.Genome, points []Point) (float64, float64, float64, error) {

	if len(points) != 0 {

		network, err := neat.NewNetwork(genome)
		if err == nil {

			outputs := make([]float64, network.OutputCount())
			loss_function := backprop.CrossEntropyLoss{}
			total_loss := 0.0
			correct := 0
			for _, point := range points {
				if err := network.Activate([]float64{point.X, point.Y}, outputs); err == nil {

					value, err := loss_function.Compute(outputs, []float64{point.Label}, nil)
					if err == nil {

						total_loss += value
						predicted := 0.0
						if outputs[0] >= 0.5 {
							predicted = 1
						}
						if predicted == point.Label {
							correct++
						}

					} else {
						return 0, 0, 0, err
					}

				} else {
					return 0, 0, 0, err
				}

			}
			average_loss := total_loss / float64(len(points))
			accuracy := float64(correct) / float64(len(points))
			connections := genome.EnabledConnectionCount()
			penalty := 1 + s.config.ConnectionPenalty*math.Sqrt(float64(connections))
			fitness := -average_loss * penalty
			return fitness, average_loss, accuracy, nil

		} else {
			return 0, 0, 0, err
		}

	} else {
		return 0, 0, 0, nil
	}

}

func (s *Session) fitnessOf(genome *neat.Genome) (float64, error) {

	fitness, _, _, err := s.scoreGenome(genome, s.points)
	return fitness, err

}

func (s *Session) refreshMetrics() error {

	if s.champion != nil {

		fitness, loss, accuracy, err := s.scoreGenome(s.champion, s.points)
		if err == nil {

			s.fitness = fitness
			s.loss = loss
			s.accuracy = accuracy
			if len(s.testPoints) > 0 {

				_, _, test_accuracy, err := s.scoreGenome(s.champion, s.testPoints)
				if err == nil {

					s.testAccuracy = test_accuracy
					s.hasTest = true

				} else {
					return err
				}

			} else {

				s.testAccuracy = 0
				s.hasTest = false

			}
			return nil

		} else {
			return err
		}

	} else {
		return nil
	}

}

func (s *Session) setChampion(genome *neat.Genome) error {

	if genome != nil {

		s.champion = genome.Clone()
		fitness, loss, accuracy, err := s.scoreGenome(s.champion, s.points)
		if err == nil {

			s.fitness = fitness
			s.loss = loss
			s.accuracy = accuracy
			if len(s.testPoints) > 0 {

				_, _, test_accuracy, err := s.scoreGenome(s.champion, s.testPoints)
				if err == nil {

					s.testAccuracy = test_accuracy
					s.hasTest = true

				} else {
					return err
				}

			} else {

				s.testAccuracy = 0
				s.hasTest = false

			}
			return nil

		} else {
			return err
		}

	} else {
		return nil
	}

}

func (s *Session) pruneTrainers() {

	active := make(map[int]bool)
	for _, genome := range s.population.Genomes() {
		active[genome.ID] = true
	}
	for id := range s.trainers {
		if active[id] != true {
			delete(s.trainers, id)
		}
	}

}

// Evolve trains the current population briefly, evaluates it, and produces the
// next NEAT generation.
func (s *Session) Evolve() error {

	if len(s.points) != 0 {

		if err := s.trainPopulation(s.config.BackpropIterations); err == nil {

			stats, err := s.population.Epoch(neat.EvaluatorFunc(s.fitnessOf), nil)
			if err == nil {

				s.generation = stats.Generation
				s.species = stats.SpeciesCount
				s.pruneTrainers()
				best := s.population.BestGenome()
				if best == nil {

					genomes := s.population.Genomes()
					if len(genomes) > 0 {
						best = genomes[0]
					}

				}
				return s.setChampion(best)

			} else {
				return err
			}

		} else {
			return err
		}
	} else {
		return errors.New("Session.Evolve: add at least one training point first")
	}

}

// BackpropMore applies supervised gradient steps to every current genome and
// selects the best current genome for display without changing topology.
func (s *Session) BackpropMore(iterations int) error {

	if len(s.points) != 0 {

		if iterations <= 0 {
			iterations = s.config.BackpropIterations
		}
		if iterations > 500 {
			iterations = 500
		}
		if err := s.trainPopulation(iterations); err == nil {

			genomes := s.population.Genomes()
			if len(genomes) != 0 {

				best := genomes[0]
				best_fitness := math.Inf(-1)
				for _, genome := range genomes {

					fitness, err := s.fitnessOf(genome)
					if err == nil {

						genome.Fitness = fitness
						if fitness > best_fitness {

							best_fitness = fitness
							best = genome

						}

					} else {
						return err
					}

				}
				return s.setChampion(best)

			} else {
				return nil
			}

		} else {
			return err
		}

	} else {
		return errors.New("Session.BackpropMore: add at least one training point first")
	}

}

// GenerateGrid evaluates the current champion over a regular grid.
func (s *Session) PredictGrid(width, height int) ([]byte, error) {

	if width >= 1 && height >= 1 && width <= 512 && height <= 512 {

		if s.champion != nil {

			network, err := neat.NewNetwork(s.champion)
			if err == nil {

				outputs := make([]float64, network.OutputCount())
				grid := make([]byte, width*height)
				for row := 0; row < height; row++ {

					y := 1 - 2*(float64(row)+0.5)/float64(height)
					for column := 0; column < width; column++ {

						x := -1 + 2*(float64(column)+0.5)/float64(width)
						if err := network.Activate([]float64{x, y}, outputs); err == nil {

							probability := outputs[0]
							if probability < 0 {
								probability = 0
							}
							if probability > 1 {
								probability = 1
							}
							if math.IsNaN(probability) == true {
								probability = 0.5
							}
							grid[row*width+column] = byte(math.Round(probability * 255))

						} else {
							return nil, err
						}

					}

				}
				return grid, nil

			} else {
				return nil, err
			}

		} else {
			return nil, errors.New("Session.PredictGrid: no champion")
		}
	} else {
		return nil, fmt.Errorf("Session.PredictGrid: Invalid dimensions %dx%d", width, height)
	}

}

// PredictPoint evaluates one normalized coordinate.
func (s *Session) PredictPoint(x, y float64) (float64, error) {

	if s.champion != nil {

		network, err := neat.NewNetwork(s.champion)
		if err == nil {

			outputs := make([]float64, network.OutputCount())
			if err := network.Activate([]float64{x, y}, outputs); err == nil {

				return outputs[0], nil
			} else {
				return 0, err
			}

		} else {
			return 0, err
		}

	} else {
		return 0, errors.New("Session.PredictPoint: no champion")
	}

}

// State returns a copy of the current UI state.
func (s *Session) State() SessionState {

	points := append([]Point{}, s.points...)
	test_points := append([]Point{}, s.testPoints...)
	connections := 0
	if s.champion != nil {
		connections = s.champion.EnabledConnectionCount()
	}
	return SessionState{
		Config:     s.config,
		Dataset:    s.dataset,
		Generation: s.generation,
		Species:    s.species,
		Stats: SessionStats{
			Fitness:      s.fitness,
			Loss:         s.loss,
			Accuracy:     s.accuracy,
			TestAccuracy: s.testAccuracy,
			HasTest:      s.hasTest,
			Nodes:        len(s.championNodes()),
			Connections:  connections,
		},
		TrainingPoints: points,
		TestPoints:     test_points,
		Graph:          BuildGraphView(s.champion),
	}

}

func (s *Session) championNodes() []neat.NodeGene {
	if s.champion != nil {

		return s.champion.Nodes
	} else

	// SortedPresets exposes the supported preset names in UI order.
	{
		return nil
	}

}
