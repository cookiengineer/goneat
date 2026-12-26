package simulation

import "github.com/cookiengineer/goneat/agent"
import "context"

// ChannelRunner evaluates agents concurrently, one goroutine per agent, with a
// lock-step barrier each tick. It scales to many cores while producing exactly
// the same result as InlineRunner for a given seed.
type ChannelRunner struct {
	// Buffer is the channel buffer size. Zero gives a strict per-tick barrier.
	Buffer int
}

// Name implements Runner.
func (ChannelRunner) Name() string { return "channel" }

// Run implements Runner.
func (r ChannelRunner) Run(ctx context.Context, world World, agents []*agent.Agent, config RunConfig) error {

	if err := validate(world, agents); err == nil {

		buffer := r.Buffer
		if buffer < 0 {
			buffer = 0
		}
		output_dimensions := world.ControlDimensions()

		ports := make([]Port, len(agents))
		for index := range ports {
			ports[index] = Port{
				Inputs:  make(chan []float64, buffer),
				Outputs: make(chan ActivationResult, buffer),
				Done:    make(chan struct{}),
			}
		}

		for index, current := range agents {
			go func(agent_current *agent.Agent, port Port) {

				defer close(port.Done)
				for frame := range port.Inputs {

					outputs := make([]float64, output_dimensions)
					activate_err := agent_current.Activate(frame, outputs)
					select {

					case port.Outputs <- ActivationResult{Outputs: outputs, Err: activate_err}:
					case <-ctx.Done():
						return

					}

				}

			}(current, ports[index])
		}

		var run_err error
		for tick := 0; tick < config.Ticks; tick++ {

			is_done, tick_err := runChannelTick(tick, ctx, world, agents, ports, config)
			if tick_err == nil {

				if is_done == true {
					break
				}

			} else {

				run_err = tick_err
				break

			}

		}

		for index := range ports {
			close(ports[index].Inputs)
		}

		for index := range ports {
			<-ports[index].Done
		}

		return run_err

	} else {
		return err
	}

}
