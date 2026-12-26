package memorybabi

// Checkpoint stores the trained controller connection weights and projector
// parameters plus the metrics recorded at training time.
type Checkpoint struct {
	Version           int       `json:"version"`
	Seed              int64     `json:"seed"`
	Epochs            int       `json:"epochs"`
	Loss              float64   `json:"loss"`
	TrainAccuracy     float64   `json:"train_accuracy"`
	EvalAccuracy      float64   `json:"eval_accuracy"`
	ConnectionWeights []float64 `json:"connection_weights"`
	ProjectorWeights  []float64 `json:"projector_weights"`
	ProjectorBias     []float64 `json:"projector_bias"`
	ProjectorScale    []float64 `json:"projector_scale,omitempty"`
	ProjectorBeta     []float64 `json:"projector_beta,omitempty"`
}
