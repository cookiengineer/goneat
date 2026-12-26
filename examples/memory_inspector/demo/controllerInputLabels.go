package memorydemo

import "fmt"

func controllerInputLabels() []string {

	labels := []string{"is write", "key.x", "key.y", "value", "is query", "query.x", "query.y"}
	for i := 0; i < memoryWidth; i++ {
		labels = append(labels, fmt.Sprintf("prev read %d", i))
	}
	for i := 0; i < latentCount; i++ {
		labels = append(labels, fmt.Sprintf("prev latent %d", i))
	}
	for i := 0; i < memoryWidth; i++ {
		labels = append(labels, fmt.Sprintf("read %d", i))
	}
	for i := 0; i < latentCount; i++ {
		labels = append(labels, fmt.Sprintf("latent %d", i))
	}
	return labels

}
