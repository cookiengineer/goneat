package benchmarks

import "math"

// stepCartPole advances the physics one timestep. action 0 pushes left, 1
// pushes right. Equations follow the OpenAI Gym implementation.
func stepCartPole(state [4]float64, action int) [4]float64 {

	x, x_dot, theta, theta_dot := state[0], state[1], state[2], state[3]

	force := -cartForceMag

	if action == 1 {
		force = cartForceMag
	}

	cos_theta := math.Cos(theta)
	sin_theta := math.Sin(theta)
	temp := (force + cartPoleMassLength*theta_dot*theta_dot*sin_theta) / cartTotalMass
	theta_acc := (cartGravity*sin_theta - cos_theta*temp) /
		(cartLength * (4.0/3.0 - cartMassPole*cos_theta*cos_theta/cartTotalMass))
	x_acc := temp - cartPoleMassLength*theta_acc*cos_theta/cartTotalMass

	x += cartTau * x_dot
	x_dot += cartTau * x_acc
	theta += cartTau * theta_dot
	theta_dot += cartTau * theta_acc
	return [4]float64{x, x_dot, theta, theta_dot}

}
