package main

import "github.com/cookiengineer/goneat/engine/random"
import "math"

type pongLane struct {
	ballX, ballY   float64
	ballVX, ballVY float64
	goodY          float64
	evilY          float64
	goodTarget     float64
	event          float64
	score          int
	conceded       int
	hits           int
}

func (l *pongLane) serve(rng *random.Rand) {

	l.ballX = 0
	l.ballY = rng.Float64()*1.2 - 0.6
	l.goodY = 0
	l.evilY = 0
	l.goodTarget = 0

	direction := 1.0

	if rng.Float64() < 0.5 {
		direction = -1
	}

	angle := (rng.Float64()*0.8 - 0.4) // radians-ish spread
	l.ballVX = direction * ballSpeed * math.Cos(angle)
	l.ballVY = ballSpeed * math.Sin(angle)

}
