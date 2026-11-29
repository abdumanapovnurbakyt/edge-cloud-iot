package kz.enu.edgecloud.common;

/**
 * Output of the edge model for a frame.
 *
 * @param probability probability of a threat (fire or smoke), in [0, 1]
 * @param inferenceMs model inference time on the edge node, milliseconds
 */
public record EdgeResult(double probability, double inferenceMs) {

    public EdgeResult {
        BinaryPrediction.requireProbability(probability);
    }

    public int label() {
        return BinaryPrediction.label(probability);
    }

    public double confidence() {
        return BinaryPrediction.confidence(probability);
    }

    public double entropy() {
        return BinaryPrediction.entropy(probability);
    }
}
