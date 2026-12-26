package simulation

import "github.com/cookiengineer/goneat/agent"
import "context"

// InlineRunner executes the lock-step loop sequentially. It is the
// deterministic reference used by tests; ChannelRunner must match it exactly.
type InlineRunner struct{}

// Name implements Runner.
func (InlineRunner) Name() string { return "inline" }

// Run implements Runner.
func (InlineRunner) Run(ctx context.Context, world World, agents []*agent.Agent, config RunConfig) error {

	if err := validate(world, agents); err == nil {

		outputs := make([][]float64, len(agents))
		for index := range outputs {
			outputs[index] = make([]float64, world.ControlDimensions())
		}

		for tick := 0; tick < config.Ticks; tick++ {

			is_done, tick_err := runInlineTick(tick, ctx, world, agents, outputs, config)
			if tick_err == nil {

				if is_done == true {
					return nil
				}

			} else {
				return tick_err
			}

		}

		return nil

	} else {
		return err
	}

}
