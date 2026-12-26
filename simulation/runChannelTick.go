package simulation

import "github.com/cookiengineer/goneat/agent"
import "context"

func runChannelTick(tick int, ctx context.Context, world World, agents []*agent.Agent, ports []Port, config RunConfig) (bool, error) {

	if err := ctx.Err(); err == nil {

		sensors, sensor_err := validateSensorFrames(world, agents)
		if sensor_err == nil {

			for index := range agents {
				select {

				case ports[index].Inputs <- sensors[index]:
				case <-ctx.Done():
					return false, ctx.Err()

				}
			}

			var activate_err error
			controls := make([][]float64, len(agents))
			for index := range agents {

				var result ActivationResult
				select {

				case result = <-ports[index].Outputs:
				case <-ctx.Done():
					return false, ctx.Err()

				}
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
					return validateDone(world.Done(), len(agents))
				} else {
					return false, feedback_err
				}

			} else {
				return false, activate_err
			}

		} else {
			return false, sensor_err
		}

	} else {
		return false, err
	}

}
