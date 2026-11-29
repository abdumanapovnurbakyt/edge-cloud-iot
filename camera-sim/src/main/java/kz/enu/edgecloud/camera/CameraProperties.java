package kz.enu.edgecloud.camera;

import java.nio.file.Path;
import java.time.Duration;
import java.util.Objects;
import org.springframework.boot.context.properties.ConfigurationProperties;

/**
 * Settings of the camera emulator ({@code camera.*} in application.yml). Every value can be
 * overridden by an environment variable, e.g. {@code CAMERA_COUNT=4} or {@code CAMERA_FOLDER_PATH=/data/test}.
 *
 * @param autostart       publish frames on startup (switched off in context tests)
 * @param count           number of cameras
 * @param fps             frames per second of each camera
 * @param framesPerCamera frames each camera publishes before stopping; 0 means endless
 * @param seed            seed for synthetic images and for shuffling folder images
 * @param source          where images come from
 */
@ConfigurationProperties("camera")
public record CameraProperties(
        boolean autostart,
        int count,
        double fps,
        int framesPerCamera,
        long seed,
        Source source,
        Synthetic synthetic,
        Folder folder,
        Mqtt mqtt) {

    public CameraProperties {
        if (count <= 0) {
            throw new IllegalArgumentException("camera.count must be > 0, got " + count);
        }
        if (!(fps > 0)) {
            throw new IllegalArgumentException("camera.fps must be > 0, got " + fps);
        }
        if (framesPerCamera < 0) {
            throw new IllegalArgumentException("camera.frames-per-camera must be >= 0, got " + framesPerCamera);
        }
        Objects.requireNonNull(source, "camera.source");
        Objects.requireNonNull(mqtt, "camera.mqtt");
    }

    public enum Source {
        /** Generated images with random labels; no dataset needed. */
        SYNTHETIC,
        /** Images from a folder laid out like D-Fire: {@code images/*.jpg} and {@code labels/*.txt}. */
        FOLDER
    }

    /**
     * @param poolSize    number of distinct images
     * @param imageSize   width and height in pixels (D-Fire images are 416×416)
     * @param threatRatio share of images labelled as threat
     */
    public record Synthetic(int poolSize, int imageSize, double threatRatio) {
    }

    /**
     * @param path    D-Fire split folder (with {@code images/} and {@code labels/}) or a plain folder of JPEGs
     * @param shuffle shuffle the image order with {@link CameraProperties#seed()}
     */
    public record Folder(Path path, boolean shuffle) {
    }

    /**
     * @param brokerUrl      e.g. {@code tcp://mosquitto:1883}
     * @param clientIdPrefix each camera connects as {@code <prefix>-<cameraId>}
     * @param qos            MQTT quality of service, 0 or 1
     * @param reconnectDelay pause between connection attempts while the broker is unavailable
     */
    public record Mqtt(String brokerUrl, String clientIdPrefix, int qos, Duration reconnectDelay) {

        public Mqtt {
            Objects.requireNonNull(brokerUrl, "camera.mqtt.broker-url");
            Objects.requireNonNull(clientIdPrefix, "camera.mqtt.client-id-prefix");
            Objects.requireNonNull(reconnectDelay, "camera.mqtt.reconnect-delay");
            if (qos < 0 || qos > 1) {
                throw new IllegalArgumentException("camera.mqtt.qos must be 0 or 1, got " + qos);
            }
        }
    }
}
