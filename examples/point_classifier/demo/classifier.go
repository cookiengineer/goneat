package pointclassifier

import (
	"errors"
	"fmt"
	"math"
	"sort"

	"github.com/cookiengineer/goneat/engine/backprop"
	"github.com/cookiengineer/goneat/engine/neat"
	"github.com/cookiengineer/goneat/engine/random"
)

const DefaultPresetPoints = 160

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

// SessionStats summarizes the currently displayed champion.
type SessionStats struct {
	Fitness      float64 `json:"fitness"`
	Loss         float64 `json:"loss"`
	Accuracy     float64 `json:"accuracy"`
	TestAccuracy float64 `json:"test_accuracy"`
	HasTest      bool    `json:"has_test"`
	Nodes        int     `json:"nodes"`
	Connections  int     `json:"connections"`
}

// SessionState is the complete JSON state consumed by the browser frontend.
type SessionState struct {
	Config         Config       `json:"config"`
	Dataset        string       `json:"dataset"`
	Generation     int          `json:"generation"`
	Species        int          `json:"species"`
	Stats          SessionStats `json:"stats"`
	TrainingPoints []Point      `json:"training_points"`
	TestPoints     []Point      `json:"test_points"`
	Graph          GraphView    `json:"graph"`
}

// NewSession creates a deterministic classifier demo session.
func NewSession(config Config) (*Session, error) {

	if err := config.Validate(); err != nil {
		return nil, err
	}
	session := &Session{
		config:   config,
		rng:      random.New(config.Seed),
		trainers: make(map[int]*backprop.Trainer),
		dataset:  DatasetCustom,
	}
	if err := session.initPopulation(); err != nil {
		return nil, err
	}
	if err := session.SetPreset(DatasetCircle, DefaultPresetPoints); err != nil {
		return nil, err
	}
	return session, nil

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
	if err != nil {
		return err
	}
	s.population = population
	s.trainers = make(map[int]*backprop.Trainer)
	s.generation = 0
	s.species = 0
	if len(population.Genomes()) > 0 {
		s.champion = population.Genomes()[0].Clone()
	}
	return nil

}

// ResetPopulation restarts evolution with the current configuration while
// keeping the current points.
func (s *Session) ResetPopulation() error {

	s.rng = random.New(s.config.Seed)
	if err := s.initPopulation(); err != nil {
		return err
	}
	return s.refreshMetrics()

}

// SetConfig updates the live optimization parameters. Changes to population
// or topology-generation settings reset the population while preserving data.
func (s *Session) SetConfig(config Config) error {

	if err := config.Validate(); err != nil {
		return err
	}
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
	if needs_reset == true {
		return s.ResetPopulation()
	}
	if optimizer_changed == true {
		s.trainers = make(map[int]*backprop.Trainer)
	}
	for _, trainer := range s.trainers {
		trainer.SetRate(config.LearningRate)
	}
	return s.refreshMetrics()

}

// SetPreset loads a deterministic preset dataset and resets test points.
func (s *Session) SetPreset(kind string, count int) error {

	if kind == DatasetCustom {
		s.points = nil
		s.testPoints = nil
		s.dataset = DatasetCustom
		return s.refreshMetrics()
	}
	all, err := GeneratePreset(kind, count, s.config.Seed)
	if err != nil {
		return err
	}
	s.points, s.testPoints = splitTrainTest(all, 0.75)
	s.dataset = kind
	return s.refreshMetrics()

}

// AddPoint appends a custom training point in normalized space.
func (s *Session) AddPoint(x, y, label float64) error {

	if math.IsNaN(x) || math.IsNaN(y) || math.IsInf(x, 0) || math.IsInf(y, 0) {
		return errors.New("Session.AddPoint: coordinates must be finite")
	}
	if label != 0 && label != 1 {
		return fmt.Errorf("Session.AddPoint: label must be 0 or 1, got %v", label)
	}
	s.points = append(s.points, Point{X: clampPoint(x), Y: clampPoint(y), Label: label})
	s.testPoints = nil
	s.dataset = DatasetCustom
	return s.refreshMetrics()

}

// ClearPoints removes all training and test points.
func (s *Session) ClearPoints() error {

	s.points = nil
	s.testPoints = nil
	s.dataset = DatasetCustom
	return s.refreshMetrics()

}

func (s *Session) trainerFor(genome *neat.Genome) *backprop.Trainer {

	if trainer, ok := s.trainers[genome.ID]; ok == true {
		return trainer
	}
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

}

func (s *Session) trainGenome(genome *neat.Genome, steps int) error {

	if steps <= 0 || len(s.points) == 0 {
		return nil
	}
	network, err := neat.NewNetwork(genome)
	if err != nil {
		return err
	}
	trainer := s.trainerFor(genome)
	loss := backprop.CrossEntropyLoss{}
	for step := 0; step < steps; step++ {
		point := s.points[s.rng.Intn(len(s.points))]
		if _, err := trainer.Learn(genome, network, []float64{point.X, point.Y}, []float64{point.Label}, loss); err != nil {
			return err
		}
	}
	return nil

}

func (s *Session) trainPopulation(steps int) error {

	if steps <= 0 || len(s.points) == 0 {
		return nil
	}
	for _, genome := range s.population.Genomes() {
		if err := s.trainGenome(genome, steps); err != nil {
			return err
		}
	}
	return nil

}

func (s *Session) scoreGenome(genome *neat.Genome, points []Point) (float64, float64, float64, error) {

	if len(points) == 0 {
		return 0, 0, 0, nil
	}
	network, err := neat.NewNetwork(genome)
	if err != nil {
		return 0, 0, 0, err
	}
	outputs := make([]float64, network.OutputCount())
	loss_function := backprop.CrossEntropyLoss{}
	total_loss := 0.0
	correct := 0
	for _, point := range points {
		if err := network.Activate([]float64{point.X, point.Y}, outputs); err != nil {
			return 0, 0, 0, err
		}
		value, err := loss_function.Compute(outputs, []float64{point.Label}, nil)
		if err != nil {
			return 0, 0, 0, err
		}
		total_loss += value
		predicted := 0.0
		if outputs[0] >= 0.5 {
			predicted = 1
		}
		if predicted == point.Label {
			correct++
		}
	}
	average_loss := total_loss / float64(len(points))
	accuracy := float64(correct) / float64(len(points))
	connections := genome.EnabledConnectionCount()
	penalty := 1 + s.config.ConnectionPenalty*math.Sqrt(float64(connections))
	fitness := -average_loss * penalty
	return fitness, average_loss, accuracy, nil

}

func (s *Session) fitnessOf(genome *neat.Genome) (float64, error) {
	fitness, _, _, err := s.scoreGenome(genome, s.points)
	return fitness, err

}

func (s *Session) refreshMetrics() error {

	if s.champion == nil {
		return nil
	}
	fitness, loss, accuracy, err := s.scoreGenome(s.champion, s.points)
	if err != nil {
		return err
	}
	s.fitness = fitness
	s.loss = loss
	s.accuracy = accuracy
	if len(s.testPoints) > 0 {
		_, _, test_accuracy, err := s.scoreGenome(s.champion, s.testPoints)
		if err != nil {
			return err
		}
		s.testAccuracy = test_accuracy
		s.hasTest = true
	} else {
		s.testAccuracy = 0
		s.hasTest = false
	}
	return nil

}

func (s *Session) setChampion(genome *neat.Genome) error {

	if genome == nil {
		return nil
	}
	s.champion = genome.Clone()
	fitness, loss, accuracy, err := s.scoreGenome(s.champion, s.points)
	if err != nil {
		return err
	}
	s.fitness = fitness
	s.loss = loss
	s.accuracy = accuracy
	if len(s.testPoints) > 0 {
		_, _, test_accuracy, err := s.scoreGenome(s.champion, s.testPoints)
		if err != nil {
			return err
		}
		s.testAccuracy = test_accuracy
		s.hasTest = true
	} else {
		s.testAccuracy = 0
		s.hasTest = false
	}
	return nil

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

	if len(s.points) == 0 {
		return errors.New("Session.Evolve: add at least one training point first")
	}
	if err := s.trainPopulation(s.config.BackpropIterations); err != nil {
		return err
	}
	stats, err := s.population.Epoch(neat.EvaluatorFunc(s.fitnessOf), nil)
	if err != nil {
		return err
	}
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

}

// BackpropMore applies supervised gradient steps to every current genome and
// selects the best current genome for display without changing topology.
func (s *Session) BackpropMore(iterations int) error {

	if len(s.points) == 0 {
		return errors.New("Session.BackpropMore: add at least one training point first")
	}
	if iterations <= 0 {
		iterations = s.config.BackpropIterations
	}
	if iterations > 500 {
		iterations = 500
	}
	if err := s.trainPopulation(iterations); err != nil {
		return err
	}
	genomes := s.population.Genomes()
	if len(genomes) == 0 {
		return nil
	}
	best := genomes[0]
	best_fitness := math.Inf(-1)
	for _, genome := range genomes {
		fitness, err := s.fitnessOf(genome)
		if err != nil {
			return err
		}
		genome.Fitness = fitness
		if fitness > best_fitness {
			best_fitness = fitness
			best = genome
		}
	}
	return s.setChampion(best)

}

// GenerateGrid evaluates the current champion over a regular grid.
func (s *Session) PredictGrid(width, height int) ([]byte, error) {

	if width < 1 || height < 1 || width > 512 || height > 512 {
		return nil, fmt.Errorf("Session.PredictGrid: invalid dimensions %dx%d", width, height)
	}
	if s.champion == nil {
		return nil, errors.New("Session.PredictGrid: no champion")
	}
	network, err := neat.NewNetwork(s.champion)
	if err != nil {
		return nil, err
	}
	outputs := make([]float64, network.OutputCount())
	grid := make([]byte, width*height)
	for row := 0; row < height; row++ {
		y := 1 - 2*(float64(row)+0.5)/float64(height)
		for column := 0; column < width; column++ {
			x := -1 + 2*(float64(column)+0.5)/float64(width)
			if err := network.Activate([]float64{x, y}, outputs); err != nil {
				return nil, err
			}
			probability := outputs[0]
			if probability < 0 {
				probability = 0
			}
			if probability > 1 {
				probability = 1
			}
			if math.IsNaN(probability) {
				probability = 0.5
			}
			grid[row*width+column] = byte(math.Round(probability * 255))
		}
	}
	return grid, nil

}

// PredictPoint evaluates one normalized coordinate.
func (s *Session) PredictPoint(x, y float64) (float64, error) {

	if s.champion == nil {
		return 0, errors.New("Session.PredictPoint: no champion")
	}
	network, err := neat.NewNetwork(s.champion)
	if err != nil {
		return 0, err
	}
	outputs := make([]float64, network.OutputCount())
	if err := network.Activate([]float64{x, y}, outputs); err != nil {
		return 0, err
	}
	return outputs[0], nil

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
	if s.champion == nil {
		return nil
	}
	return s.champion.Nodes
}

// SortedPresets exposes the supported preset names in UI order.
func SortedPresets() []string {
	presets := []string{DatasetCustom, DatasetCircle, DatasetXOR, DatasetGaussians, DatasetSpiral}
	sort.Strings(presets)
	return presets
}
