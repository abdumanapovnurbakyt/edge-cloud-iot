package kz.enu.edgecloud.edge.mqtt;

import com.fasterxml.jackson.databind.ObjectMapper;
import kz.enu.edgecloud.edge.EdgeProperties;
import kz.enu.edgecloud.edge.pipeline.EdgePipeline;
import org.springframework.boot.actuate.health.Health;
import org.springframework.boot.actuate.health.HealthIndicator;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;

/**
 * MQTT intake. Can be switched off with {@code edge.mqtt.enabled=false} (context tests).
 */
@Configuration(proxyBeanMethods = false)
@ConditionalOnProperty(prefix = "edge.mqtt", name = "enabled", havingValue = "true", matchIfMissing = true)
class MqttConfig {

    @Bean
    MqttFrameSubscriber mqttFrameSubscriber(EdgeProperties properties, ObjectMapper mapper, EdgePipeline pipeline) {
        return new MqttFrameSubscriber(properties.mqtt(), mapper, pipeline);
    }

    /** Shown as "mqtt" in /actuator/health; Docker Compose waits for it before starting cameras. */
    @Bean
    HealthIndicator mqttHealthIndicator(MqttFrameSubscriber subscriber) {
        return () -> (subscriber.isSubscribed() ? Health.up() : Health.down())
                .withDetail("broker", subscriber.brokerUrl())
                .build();
    }
}
