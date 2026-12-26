package simulation

import "github.com/cookiengineer/goneat/agent"
import "context"

func runInlineTick(tick int, ctx context.Context, world World, agents []*agent.Agent, outputs [][]float64, config RunConfig) (bool, error) {

	if err := ctx.Err(); err == nil {

		sensors, sensor_err := validateSensorFrames(world, agents)
		if sensor_err == nil {

			var activate_err error
			for index, current := range agents {

				if err := current.Activate(sensors[index], outputs[index]); err != nil {

					activate_err = err
					break

				}

			}

			if activate_err == nil {

				world.Apply(outputs)
				world.Step(config.DT)

				feedback_err := applyFeedback(buildStepContext(tick, world, sensors, outputs, agents), agents, config)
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
