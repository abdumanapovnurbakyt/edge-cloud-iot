package kz.enu.edgecloud.common;

/**
 * MQTT topic names.
 */
public final class Topics {

    /** Subscription filter matching frames of all cameras. */
    public static final String ALL_FRAMES = "cameras/+/frames";

    private Topics() {
    }

    /** Topic a camera publishes its frames to. */
    public static String frames(String cameraId) {
        return "cameras/" + cameraId + "/frames";
    }
}
