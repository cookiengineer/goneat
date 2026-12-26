package memorydemo

import "fmt"

func controllerOutputLabels() []string {

	labels := []string{"value -1", "value +1"}
	for i := 0; i < latentCount; i++ {
		labels = append(labels, fmt.Sprintf("latent %d", i))
	}
	return labels

}
