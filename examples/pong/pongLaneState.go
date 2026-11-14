package main

type pongLaneState struct {
	BallX    float64 `json:"ball_x"`
	BallY    float64 `json:"ball_y"`
	BallVX   float64 `json:"ball_vx"`
	BallVY   float64 `json:"ball_vy"`
	GoodY    float64 `json:"good_y"`
	EvilY    float64 `json:"evil_y"`
	Event    float64 `json:"event"`
	Score    int     `json:"score"`
	Conceded int     `json:"conceded"`
	Hits     int     `json:"hits"`
}
