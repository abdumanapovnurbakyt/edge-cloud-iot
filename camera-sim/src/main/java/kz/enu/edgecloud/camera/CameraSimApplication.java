package kz.enu.edgecloud.camera;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * Camera emulator: reads images from a folder and publishes them as frames to MQTT
 * with a configured rate and load profile.
 */
@SpringBootApplication
public class CameraSimApplication {

    public static void main(String[] args) {
        SpringApplication.run(CameraSimApplication.class, args);
    }
}
