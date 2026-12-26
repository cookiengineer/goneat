package memorydemo

type statsView struct {
	Epochs       int     `json:"epochs"`
	TargetEpochs int     `json:"target_epochs"`
	Loss         float64 `json:"loss"`
	Accuracy     float64 `json:"accuracy"`
	Nodes        int     `json:"nodes"`
	Connections  int     `json:"connections"`
	CPPNNodes    int     `json:"cppn_nodes"`
	CPPNLinks    int     `json:"cppn_connections"`
	Trained      bool    `json:"trained"`
}
