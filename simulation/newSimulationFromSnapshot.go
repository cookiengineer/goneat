package simulation

import "github.com/cookiengineer/goneat/agent"
import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "encoding/json"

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
