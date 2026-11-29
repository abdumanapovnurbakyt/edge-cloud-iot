package kz.enu.edgecloud.edge.model;

import java.time.Duration;
import kz.enu.edgecloud.common.DeterministicScore;

/**
 * Stub used until the real ONNX model exists (stage 3): the probability is a hash of the image,
 * the inference time is a fixed sleep. Neither says anything about real accuracy or speed.
 */
public final class StubEdgeModel implements EdgeModel {

    private final Duration simulatedLatency;
    private final String salt;

    public StubEdgeModel(Duration simulatedLatency, String salt) {
        this.simulatedLatency = simulatedLatency;
        this.salt = salt;
    }

    @Override
    public double predict(byte[] jpeg) {
        if (!simulatedLatency.isZero()) {
            try {
                Thread.sleep(simulatedLatency);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                throw new IllegalStateException("interrupted while simulating inference", e);
            }
        }
        return DeterministicScore.of(jpeg, salt);
    }
}
