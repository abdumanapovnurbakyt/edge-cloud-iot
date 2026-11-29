package kz.enu.edgecloud.camera;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.boot.context.properties.ConfigurationPropertiesScan;

/**
 * Camera emulator: reads or generates images and publishes them as frames to MQTT
 * with a configured rate. Exits when every camera has published its frames.
 */
@SpringBootApplication
@ConfigurationPropertiesScan
public class CameraSimApplication {

    public static void main(String[] args) {
        // The runner publishes all frames synchronously; afterwards the process exits with its code.
        System.exit(SpringApplication.exit(SpringApplication.run(CameraSimApplication.class, args)));
    }
}
