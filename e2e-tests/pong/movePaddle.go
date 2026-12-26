package main

func movePaddle(position *float64, target, max_step float64) {

	delta := target - *position

	if delta > max_step {
		delta = max_step
	} else if delta < -max_step {
		delta = -max_step
	}

	*position += delta

	if *position > 1-paddleHalfSize {
		*position = 1 - paddleHalfSize
	} else if *position < -1+paddleHalfSize {
		*position = -1 + paddleHalfSize
	}

}
