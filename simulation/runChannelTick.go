package simulation

import "github.com/cookiengineer/goneat/agent"
import "context"

func runChannelTick(tick int, ctx context.Context, world World, agents []*agent.Agent, ports []Port, config RunConfig) (bool, error) {

	if err := ctx.Err(); err != nil {
		return false, err
	}

	sensors := world.Sensors()
	for index := range agents {
		if index < len(sensors) {
			ports[index].Inputs <- sensors[index]
		}
	}

	var activate_err error
	controls := make([][]float64, len(agents))
	for index := range agents {

		result := <-ports[index].Outputs
		if result.Err != nil {
			activate_err = result.Err
		}

		controls[index] = result.Outputs

	}

	if activate_err == nil {

		world.Apply(controls)
		world.Step(config.DT)

		feedback_err := applyFeedback(buildStepContext(tick, world, sensors, controls, agents), agents, config)
		if feedback_err == nil {
			return allDone(world.Done()), nil
		} else {
			return false, feedback_err
		}

	} else {
		return false, activate_err
	}

}
