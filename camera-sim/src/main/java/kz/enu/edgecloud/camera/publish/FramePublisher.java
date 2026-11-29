package kz.enu.edgecloud.camera.publish;

/**
 * Sends an encoded frame to a topic.
 */
@FunctionalInterface
public interface FramePublisher {

    /**
     * @throws Exception if the message could not be sent
     */
    void publish(String topic, byte[] payload) throws Exception;
}
