package kz.enu.edgecloud.cloud;

import java.time.Duration;
import kz.enu.edgecloud.common.DeterministicScore;
import org.springframework.stereotype.Component;

/**
 * Stub used until the real ONNX model exists (stage 3): the probability is a hash of the image,
 * the inference time is a fixed sleep. Neither says anything about real accuracy or speed.
 */
@Component
public class StubCloudModel implements CloudModel {

    private final String name;
    private final Duration simulatedLatency;
    private final String salt;

    public StubCloudModel(CloudModelProperties properties) {
        this.name = properties.name();
        this.simulatedLatency = properties.simulatedLatency();
        this.salt = properties.salt();
    }

    @Override
    public String name() {
        return name;
    }

    @Override
    public double predict(byte[] jpeg) {
        sleep(simulatedLatency);
        return DeterministicScore.of(jpeg, salt);
    }

    private static void sleep(Duration duration) {
        if (duration.isZero()) {
            return;
        }
        try {
            Thread.sleep(duration);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            throw new IllegalStateException("interrupted while simulating inference", e);
        }
    }
}
