package kz.enu.edgecloud.common;

import java.util.Objects;

/**
 * Answer of the cloud node to a second-opinion request.
 *
 * @param frameId     identifier of the frame
 * @param probability probability of a threat (fire or smoke), in [0, 1]
 * @param inferenceMs model inference time measured inside the cloud node, milliseconds
 * @param model       name of the cloud model
 */
public record CloudResult(String frameId, double probability, double inferenceMs, String model) {

    public CloudResult {
        Objects.requireNonNull(frameId, "frameId");
        BinaryPrediction.requireProbability(probability);
    }
}
