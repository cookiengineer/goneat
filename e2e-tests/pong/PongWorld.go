package main

import "github.com/cookiengineer/goneat/engine/neat"
import "github.com/cookiengineer/goneat/engine/random"
import "github.com/cookiengineer/goneat/simulation"
import "encoding/json"
import "math"

// PongWorld is a simulation.World implementation.
type PongWorld struct {
	agentCount int
	maxTicks   int
	ticks      int
	lanes      []pongLane
	rng        *random.Rand
}

// NewPongWorld creates a world for agentCount lanes.
func NewPongWorld(agent_count, max_ticks int) *PongWorld {
	return &PongWorld{agentCount: agent_count, maxTicks: max_ticks}
}

// SensorDimensions implements simulation.World.
func (w *PongWorld) SensorDimensions() int { return pongSensorCount }

// ControlDimensions implements simulation.World.
func (w *PongWorld) ControlDimensions() int { return 1 }

// Reset implements simulation.World.
func (w *PongWorld) Reset(seed int64) {

	w.ticks = 0
	w.rng = random.New(seed)

	if len(w.lanes) != w.agentCount {
		w.lanes = make([]pongLane, w.agentCount)
	}

	for i := range w.lanes {

		w.lanes[i] = pongLane{}
		w.lanes[i].serve(w.rng)

	}

}

// Sensors implements simulation.World.
func (w *PongWorld) Sensors() [][]float64 {

	frames := make([][]float64, w.agentCount)

	for i := range frames {

		lane := &w.lanes[i]
		frames[i] = []float64{
			clamp(lane.ballX),
			clamp(lane.ballY),
			clamp(lane.ballVX / ballSpeed),
			clamp(lane.ballVY / ballSpeed),
			clamp(lane.goodY),
		}

	}

	return frames

}

// Apply implements simulation.World.
func (w *PongWorld) Apply(controls [][]float64) {

	for i := range w.lanes {

		if i < len(controls) && len(controls[i]) > 0 {
			w.lanes[i].goodTarget = clamp(controls[i][0])
		}

	}

}

// Step implements simulation.World.
func (w *PongWorld) Step(dt float64) {

	for i := range w.lanes {
		w.stepLane(&w.lanes[i], dt)
	}

	w.ticks++

}

func (w *PongWorld) stepLane(lane *pongLane, dt float64) {

	lane.event = EventNone

	// Agent paddle moves toward its requested target.
	movePaddle(&lane.goodY, lane.goodTarget, paddleSpeed*dt)
	// Scripted opponent tracks the ball.
	movePaddle(&lane.evilY, lane.ballY, opponentSpeed*dt)

	lane.ballX += lane.ballVX * dt
	lane.ballY += lane.ballVY * dt

	if lane.ballY > 1 {

		lane.ballY = 1
		lane.ballVY = -math.Abs(lane.ballVY)

	} else if lane.ballY < -1 {

		lane.ballY = -1
		lane.ballVY = math.Abs(lane.ballVY)

	}

	// Left paddle (agent).
	if lane.ballVX < 0 && lane.ballX <= -paddleX+ballHitOffset && lane.ballX >= -paddleX-ballHitOffset {

		if math.Abs(lane.ballY-lane.goodY) <= paddleHalfSize {

			lane.ballX = -paddleX + ballHitOffset
			lane.ballVX = math.Abs(lane.ballVX)
			offset := (lane.ballY - lane.goodY) / paddleHalfSize
			lane.ballVY = ballSpeed * clamp(offset)
			lane.event = EventHit
			lane.hits++

		}

	}

	// Right paddle (opponent).
	if lane.ballVX > 0 && lane.ballX >= paddleX-ballHitOffset && lane.ballX <= paddleX+ballHitOffset {

		if math.Abs(lane.ballY-lane.evilY) <= paddleHalfSize {

			lane.ballX = paddleX - ballHitOffset
			lane.ballVX = -math.Abs(lane.ballVX)
			offset := (lane.ballY - lane.evilY) / paddleHalfSize
			lane.ballVY = ballSpeed * clamp(offset)

		}

	}

	if lane.ballX < -scoreBoundary {

		lane.conceded++
		lane.event = EventMiss
		lane.serve(w.rng)

	} else if lane.ballX > scoreBoundary {

		lane.score++
		lane.event = EventScore
		lane.serve(w.rng)

	}

}

// Done implements simulation.World.
func (w *PongWorld) Done() []bool {

	done := make([]bool, w.agentCount)

	for i := range done {
		done[i] = w.ticks >= w.maxTicks
	}

	return done

}

// Event returns the last event for a lane.
func (w *PongWorld) Event(agent_index int) float64 {

	if agent_index >= 0 && agent_index < len(w.lanes) {
		return w.lanes[agent_index].event
	} else {
		return EventNone
	}

}

// BallY returns the normalized ball height in a lane, the natural target for
// the paddle.
func (w *PongWorld) BallY(agent_index int) float64 {

	if agent_index >= 0 && agent_index < len(w.lanes) {
		return clamp(w.lanes[agent_index].ballY)
	} else {
		return 0
	}

}

// Hits returns how many times an agent has returned the ball in this episode.
func (w *PongWorld) Hits(agent_index int) int {

	if agent_index >= 0 && agent_index < len(w.lanes) {
		return w.lanes[agent_index].hits
	} else {
		return 0
	}

}

// Scores returns the total good/opponent points across all lanes.
func (w *PongWorld) Scores() (good, evil int) {

	for i := range w.lanes {

		good += w.lanes[i].score
		evil += w.lanes[i].conceded

	}

	return good, evil

}

// Tick returns the current tick.
func (w *PongWorld) Tick() int { return w.ticks }

// Snapshot implements simulation.World.
func (w *PongWorld) Snapshot() ([]byte, error) {

	lanes := make([]pongLaneState, len(w.lanes))

	for i, lane := range w.lanes {

		lanes[i] = pongLaneState{
			BallX: lane.ballX, BallY: lane.ballY,
			BallVX: lane.ballVX, BallVY: lane.ballVY,
			GoodY: lane.goodY, EvilY: lane.evilY,
			Event: lane.event, Score: lane.score,
			Conceded: lane.conceded, Hits: lane.hits,
		}

	}

	return json.Marshal(pongWorldState{
		AgentCount: w.agentCount,
		MaxTicks:   w.maxTicks,
		Ticks:      w.ticks,
		Lanes:      lanes,
		RNG:        w.rng,
	})

}

// Restore implements simulation.World.
func (w *PongWorld) Restore(data []byte) error {

	var state pongWorldState
	err := json.Unmarshal(data, &state)

	if err == nil {

		w.agentCount = state.AgentCount
		w.maxTicks = state.MaxTicks
		w.ticks = state.Ticks
		w.lanes = make([]pongLane, len(state.Lanes))

		for i, lane := range state.Lanes {

			w.lanes[i] = pongLane{
				ballX: lane.BallX, ballY: lane.BallY,
				ballVX: lane.BallVX, ballVY: lane.BallVY,
				goodY: lane.GoodY, evilY: lane.EvilY,
				event: lane.Event, score: lane.Score,
				conceded: lane.Conceded, hits: lane.Hits,
			}

		}

		if state.RNG != nil {
			w.rng = state.RNG
		} else {
			w.rng = random.New(1)
		}

		return nil

	} else {
		return err
	}

}

// NewPongSimulation builds a ready-to-run Pong training simulation.
func NewPongSimulation(population_size, max_ticks int, seed int64) (*simulation.Simulation, *PongWorld, error) {

	population, err := neat.NewPopulation(PongOptions(population_size, seed))

	if err == nil {

		world := NewPongWorld(population_size, max_ticks)
		sim, sim_err := simulation.NewSimulation(world, population, simulation.Options{
			Ticks:  max_ticks,
			DT:     1.0 / 60.0,
			Seed:   seed,
			Runner: simulation.ChannelRunner{},
			Reward: PongReward,
		})

		if sim_err == nil {
			return sim, world, nil
		} else {
			return nil, nil, sim_err
		}

	} else {
		return nil, nil, err
	}

}
