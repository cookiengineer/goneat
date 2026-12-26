package simulation

import "github.com/cookiengineer/goneat/agent"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "context"
import "encoding/json"
import "errors"
import "fmt"
import "os"

// Simulation runs a population of agents against a World, generation by
// generation.
type Simulation struct {
	world        World
	population   *neat.Population
	runner       Runner
	reward       RewardFunc
	punish       PunishFunc
	observer     neat.Observer
	brainFactory func(genome *neat.Genome) (agent.Brain, error)

	ticks    int
	dt       float64
	seed     int64
	worldRNG *random.Rand

	autoSavePath  string
	autoSaveEvery int

	generation int
	lastStats  neat.GenerationStats
	history    []neat.GenerationStats
}

// Snapshot serializes the simulation: the world's own state plus the full
// genome population (including RNG and innovation state). Partial training
// phases can be saved and resumed exactly with RestoreSimulation.
func (s *Simulation) Snapshot() ([]byte, error) {

	world_state, world_err := s.world.Snapshot()
	if world_err == nil {

		population_state, population_err := s.population.Encode()
		if population_err == nil {

			world_rng, rng_err := json.Marshal(s.worldRNG)
			if rng_err == nil {
				return json.Marshal(snapshotState{
					Format:        snapshotFormat,
					Version:       snapshotVersion,
					Seed:          s.seed,
					Generation:    s.generation,
					Ticks:         s.ticks,
					DT:            s.dt,
					AutoSavePath:  s.autoSavePath,
					AutoSaveEvery: s.autoSaveEvery,
					World:         world_state,
					Population:    population_state,
					WorldRNG:      world_rng,
					LastStats:     &s.lastStats,
					History:       s.history,
				})
			} else {
				return nil, fmt.Errorf("Simulation.Snapshot: World rng snapshot: %s", rng_err.Error())
			}

		} else {
			return nil, fmt.Errorf("Simulation.Snapshot: Population snapshot: %s", population_err.Error())
		}

	} else {
		return nil, fmt.Errorf("Simulation.Snapshot: World snapshot: %s", world_err.Error())
	}

}

// NewSimulation validates the inputs and returns a ready simulation.
func NewSimulation(world World, population *neat.Population, options Options) (*Simulation, error) {

	if world != nil {

		if population != nil {

			if world.SensorDimensions() > 0 && world.ControlDimensions() > 0 {

				simulation := &Simulation{
					world:         world,
					population:    population,
					runner:        options.Runner,
					reward:        options.Reward,
					punish:        options.Punish,
					observer:      options.Observer,
					brainFactory:  options.BrainFactory,
					ticks:         options.Ticks,
					dt:            options.DT,
					seed:          options.Seed,
					worldRNG:      random.New(options.Seed),
					autoSavePath:  options.AutoSavePath,
					autoSaveEvery: options.AutoSaveEvery,
				}

				if simulation.runner == nil {
					simulation.runner = ChannelRunner{}
				}

				if simulation.brainFactory == nil {
					simulation.brainFactory = func(genome *neat.Genome) (agent.Brain, error) {
						return agent.NewNEATBrain(genome)
					}
				}

				if simulation.ticks <= 0 {
					simulation.ticks = 1000
				}

				if simulation.dt <= 0 {
					simulation.dt = 1.0 / 60.0
				}

				return simulation, nil

			} else {
				return nil, errors.New("simulation.NewSimulation: world dimensions must be positive")
			}
		} else {
			return nil, errors.New("simulation.NewSimulation: nil population")
		}
	} else {
		return nil, errors.New("simulation.NewSimulation: nil world")
	}

}

// SaveTo writes a snapshot to a file, creating or truncating it.
func (s *Simulation) SaveTo(path string) error {

	data, snapshot_err := s.Snapshot()
	if snapshot_err == nil {
		return os.WriteFile(path, data, 0o644)
	} else {
		return snapshot_err
	}

}

// World returns the environment.
func (s *Simulation) World() World { return s.world }

// Population returns the genome population.
func (s *Simulation) Population() *neat.Population { return s.population }

// Generation returns the current generation.
func (s *Simulation) Generation() int { return s.generation }

// LastStats returns the most recent generation statistics.
func (s *Simulation) LastStats() neat.GenerationStats { return s.lastStats }

// History returns statistics for every completed generation.
func (s *Simulation) History() []neat.GenerationStats {
	return append([]neat.GenerationStats(nil), s.history...)
}

// SetBrainFactory replaces the brain factory used to build agents from
// genomes. Call this after restoring a snapshot when the original simulation
// used a non-default brain.
func (s *Simulation) SetBrainFactory(factory func(genome *neat.Genome) (agent.Brain, error)) {
	s.brainFactory = factory
}

// SetReward replaces the reward callback.
func (s *Simulation) SetReward(reward RewardFunc) { s.reward = reward }

// SetPunish replaces the punish callback.
func (s *Simulation) SetPunish(punish PunishFunc) { s.punish = punish }

// SetRunner replaces the runner.
func (s *Simulation) SetRunner(runner Runner) { s.runner = runner }

// SetObserver replaces the generation observer.
func (s *Simulation) SetObserver(observer neat.Observer) { s.observer = observer }

// SetAutoSave configures periodic snapshotting. A path of "" or an interval
// <= 0 disables it.
func (s *Simulation) SetAutoSave(path string, every int) {

	s.autoSavePath = path
	s.autoSaveEvery = every

}

// AutoSavePath returns the configured autosave path.
func (s *Simulation) AutoSavePath() string { return s.autoSavePath }

// RunEpisode builds one agent per genome and plays a single episode. Fitness
// accumulated by the callbacks stays on the genomes.
func (s *Simulation) RunEpisode(ctx context.Context) error {

	agents, build_err := s.buildAgents()
	if build_err == nil {

		s.world.Reset(s.worldRNG.Int63())

		run_err := s.runner.Run(ctx, s.world, agents, RunConfig{
			Ticks:  s.ticks,
			DT:     s.dt,
			Reward: s.reward,
			Punish: s.punish,
		})
		if run_err == nil {

			// NOTE: Fitness lives on the agent during an episode; transfer it
			// to the genome, which is the unit of evolution.
			genomes := s.population.Genomes()
			for index, current := range agents {
				if index < len(genomes) {
					genomes[index].Fitness = current.Fitness
				}
			}

			return nil

		} else {
			return run_err
		}

	} else {
		return build_err
	}

}

// RunGeneration plays an episode and then evolves the population.
func (s *Simulation) RunGeneration(ctx context.Context) (neat.GenerationStats, error) {

	episode_err := s.RunEpisode(ctx)
	if episode_err == nil {

		stats, epoch_err := s.population.Epoch(alreadyEvaluated{}, s.observer)
		if epoch_err == nil {

			s.generation = s.population.Generation()
			s.lastStats = stats
			s.history = append(s.history, stats)

			if s.autoSavePath != "" && s.autoSaveEvery > 0 && s.generation%s.autoSaveEvery == 0 {

				save_err := s.SaveTo(s.autoSavePath)
				if save_err == nil {
					return stats, nil
				} else {
					return stats, fmt.Errorf("Simulation.RunGeneration: Autosave: %s", save_err.Error())
				}

			} else {
				return stats, nil
			}

		} else {
			return neat.GenerationStats{}, epoch_err
		}

	} else {
		return neat.GenerationStats{}, episode_err
	}

}

// RunGenerations runs RunGeneration count times or until the context is
// cancelled.
func (s *Simulation) RunGenerations(ctx context.Context, count int) ([]neat.GenerationStats, error) {

	stats := make([]neat.GenerationStats, 0, count)

	var run_err error
	for index := 0; index < count && run_err == nil; index++ {

		run_err = ctx.Err()
		if run_err == nil {

			var stat neat.GenerationStats
			stat, run_err = s.RunGeneration(ctx)
			if run_err == nil {
				stats = append(stats, stat)
			}

		}

	}

	if run_err == nil {
		return stats, nil
	} else {
		return stats, run_err
	}

}

func (s *Simulation) buildAgents() ([]*agent.Agent, error) {

	genomes := s.population.Genomes()
	agents := make([]*agent.Agent, len(genomes))

	var build_err error
	for index, genome := range genomes {

		if build_err == nil {

			var brain agent.Brain
			brain, build_err = s.brainFactory(genome)
			if build_err == nil {
				agents[index] = agent.NewAgent(fmt.Sprintf("genome-%d", genome.ID), brain)
			} else {
				build_err = fmt.Errorf("Simulation.BuildAgents: Build brain for genome %d: %s", genome.ID, build_err.Error())
			}

		}

	}

	if build_err == nil {
		return agents, nil
	} else {
		return nil, build_err
	}

}

func newSimulationFromSnapshot(state snapshotState, world World, population *neat.Population) *Simulation {

	simulation := &Simulation{
		world:         world,
		population:    population,
		runner:        ChannelRunner{},
		ticks:         state.Ticks,
		dt:            state.DT,
		seed:          state.Seed,
		worldRNG:      random.New(state.Seed),
		generation:    state.Generation,
		autoSavePath:  state.AutoSavePath,
		autoSaveEvery: state.AutoSaveEvery,
		history:       append([]neat.GenerationStats(nil), state.History...),
	}

	if state.LastStats != nil {
		simulation.lastStats = *state.LastStats
	}
	if len(state.WorldRNG) > 0 {
		_ = json.Unmarshal(state.WorldRNG, simulation.worldRNG)
	}

	if simulation.ticks <= 0 {
		simulation.ticks = 1000
	}

	if simulation.dt <= 0 {
		simulation.dt = 1.0 / 60.0
	}

	simulation.brainFactory = func(genome *neat.Genome) (agent.Brain, error) {
		return agent.NewNEATBrain(genome)
	}

	return simulation

}
