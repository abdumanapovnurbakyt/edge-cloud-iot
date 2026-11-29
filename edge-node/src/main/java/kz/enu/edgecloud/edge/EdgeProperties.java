package kz.enu.edgecloud.edge;

import java.nio.file.Path;
import java.time.Duration;
import java.util.Objects;
import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Settings of the edge node ({@code edge.*} in application.yml). Every value can be overridden
 * by an environment variable, e.g. {@code EDGE_QUEUECAPACITY=50} or {@code EDGE_MQTT_BROKERURL=...}.
 *
 * @param queueCapacity       frames that may wait for inference; extra frames are dropped
 * @param inferenceThreads    threads running the edge model (an edge device has few cores)
 * @param cloudMaxConcurrency escalations sent to the cloud at the same time
 */
@ConfigurationProperties("edge")
public record EdgeProperties(
        int queueCapacity,
        int inferenceThreads,
        int cloudMaxConcurrency,
        Policy policy,
        Model model,
        Cloud cloud,
        Journal journal,
        Mqtt mqtt) {

    public EdgeProperties {
        requirePositive(queueCapacity, "edge.queue-capacity");
        requirePositive(inferenceThreads, "edge.inference-threads");
        requirePositive(cloudMaxConcurrency, "edge.cloud-max-concurrency");
        Objects.requireNonNull(policy, "edge.policy");
        Objects.requireNonNull(model, "edge.model");
        Objects.requireNonNull(cloud, "edge.cloud");
        Objects.requireNonNull(journal, "edge.journal");
        Objects.requireNonNull(mqtt, "edge.mqtt");
    }

    /** @param threshold τ of the THRESHOLD policy */
    public record Policy(double threshold) {
    }

    /**
     * @param simulatedLatency how long the stub model "thinks" per frame
     * @param salt             salt of the stub hash
     */
    public record Model(Duration simulatedLatency, String salt) {

        public Model {
            Objects.requireNonNull(salt, "edge.model.salt");
            if (simulatedLatency == null || simulatedLatency.isNegative()) {
                throw new IllegalArgumentException("edge.model.simulated-latency must be >= 0");
            }
        }
    }

    /**
     * @param baseUrl        cloud node URL; in stage 5 it points to Toxiproxy instead
     * @param connectTimeout TCP connect timeout
     * @param readTimeout    how long to wait for the answer before falling back to the edge answer
     */
    public record Cloud(String baseUrl, Duration connectTimeout, Duration readTimeout) {

        public Cloud {
            Objects.requireNonNull(baseUrl, "edge.cloud.base-url");
            Objects.requireNonNull(connectTimeout, "edge.cloud.connect-timeout");
            Objects.requireNonNull(readTimeout, "edge.cloud.read-timeout");
        }
    }

    /** @param path JSONL file with one line per frame */
    public record Journal(Path path) {

        public Journal {
            Objects.requireNonNull(path, "edge.journal.path");
        }
    }

    /**
     * @param enabled        connect to the broker at all (switched off in context tests)
     * @param brokerUrl      e.g. {@code tcp://mosquitto:1883}
     * @param clientId       MQTT client identifier
     * @param topicFilter    subscription filter for camera frames
     * @param qos            MQTT quality of service, 0 or 1
     * @param reconnectDelay pause between connection attempts while the broker is unavailable
     */
    public record Mqtt(
            boolean enabled,
            String brokerUrl,
            String clientId,
            String topicFilter,
            int qos,
            Duration reconnectDelay) {

        public Mqtt {
            Objects.requireNonNull(brokerUrl, "edge.mqtt.broker-url");
            Objects.requireNonNull(clientId, "edge.mqtt.client-id");
            Objects.requireNonNull(topicFilter, "edge.mqtt.topic-filter");
            Objects.requireNonNull(reconnectDelay, "edge.mqtt.reconnect-delay");
            if (qos < 0 || qos > 1) {
                throw new IllegalArgumentException("edge.mqtt.qos must be 0 or 1, got " + qos);
            }
        }
    }

    private static void requirePositive(int value, String name) {
        if (value <= 0) {
            throw new IllegalArgumentException(name + " must be > 0, got " + value);
        }
    }
}
