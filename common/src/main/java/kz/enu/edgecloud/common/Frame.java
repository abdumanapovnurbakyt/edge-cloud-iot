package kz.enu.edgecloud.common;

import java.util.Arrays;
import java.util.Objects;

/**
 * A single camera frame as published to MQTT.
 *
 * @param frameId      unique frame identifier, e.g. {@code cam-01-000042}
 * @param cameraId     identifier of the camera that produced the frame
 * @param capturedAtMs wall-clock capture time, epoch milliseconds
 * @param groundTruth  dataset label: 1 = fire or smoke, 0 = no threat, {@code null} = unknown.
 *                     Exists only because the environment is emulated; a real camera does not know it
 * @param jpeg         encoded JPEG image
 */
public record Frame(String frameId, String cameraId, long capturedAtMs, Integer groundTruth, byte[] jpeg) {

    public Frame {
        Objects.requireNonNull(frameId, "frameId");
        Objects.requireNonNull(cameraId, "cameraId");
        Objects.requireNonNull(jpeg, "jpeg");
        if (groundTruth != null && groundTruth != 0 && groundTruth != 1) {
            throw new IllegalArgumentException("groundTruth must be 0, 1 or null, got " + groundTruth);
        }
    }

    // Records compare arrays by reference, so equals/hashCode/toString are overridden for the image bytes.

    @Override
    public boolean equals(Object o) {
        return o instanceof Frame other
                && capturedAtMs == other.capturedAtMs
                && frameId.equals(other.frameId)
                && cameraId.equals(other.cameraId)
                && Objects.equals(groundTruth, other.groundTruth)
                && Arrays.equals(jpeg, other.jpeg);
    }

    @Override
    public int hashCode() {
        return Objects.hash(frameId, cameraId, capturedAtMs, groundTruth, Arrays.hashCode(jpeg));
    }

    @Override
    public String toString() {
        return "Frame[frameId=%s, cameraId=%s, capturedAtMs=%d, groundTruth=%s, jpeg=%d bytes]"
                .formatted(frameId, cameraId, capturedAtMs, groundTruth, jpeg.length);
    }
}
