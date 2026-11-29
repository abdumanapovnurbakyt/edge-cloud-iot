package kz.enu.edgecloud.edge;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationPropertiesScan;

/**
 * Edge node: receives camera frames over MQTT, runs the lightweight model and lets
 * the offloading policy decide whether to escalate a frame to the cloud.
 */
@SpringBootApplication
@ConfigurationPropertiesScan
public class EdgeNodeApplication {

    public static void main(String[] args) {
        SpringApplication.run(EdgeNodeApplication.class, args);
    }
}
