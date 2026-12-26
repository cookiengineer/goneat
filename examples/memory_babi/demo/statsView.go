package memorybabi

type statsView struct {
	Epochs        int     `json:"epochs"`
	TargetEpochs  int     `json:"target_epochs"`
	Loss          float64 `json:"loss"`
	TrainAccuracy float64 `json:"train_accuracy"`
	EvalAccuracy  float64 `json:"eval_accuracy"`
	Trained       bool    `json:"trained"`
	Nodes         int     `json:"nodes"`
	Connections   int     `json:"connections"`
	TrainEpisodes int     `json:"train_episodes"`
	EvalEpisodes  int     `json:"eval_episodes"`
	MaxTrainFacts int     `json:"max_train_facts"`
}
