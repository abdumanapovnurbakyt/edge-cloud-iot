package kz.enu.edgecloud.cloud;

import java.time.Duration;
import java.util.Objects;
import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Settings of the cloud model ({@code cloud.model.*} in application.yml).
 *
 * @param name              model name reported to the edge node
 * @param simulatedLatency  how long the stub model "thinks" per frame
 * @param salt              salt of the stub hash, makes cloud scores independent from edge scores
 */
@ConfigurationProperties("cloud.model")
public record CloudModelProperties(String name, Duration simulatedLatency, String salt) {

    public CloudModelProperties {
        Objects.requireNonNull(name, "cloud.model.name");
        Objects.requireNonNull(salt, "cloud.model.salt");
        if (simulatedLatency == null || simulatedLatency.isNegative()) {
            throw new IllegalArgumentException("cloud.model.simulated-latency must be >= 0");
        }
    }
}
