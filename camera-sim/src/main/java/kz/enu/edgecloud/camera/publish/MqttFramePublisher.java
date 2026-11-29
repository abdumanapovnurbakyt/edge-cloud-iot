package kz.enu.edgecloud.camera.publish;

import kz.enu.edgecloud.camera.CameraProperties;
import org.eclipse.paho.client.mqttv3.MqttClient;
import org.eclipse.paho.client.mqttv3.MqttConnectOptions;
import org.eclipse.paho.client.mqttv3.MqttException;
import org.eclipse.paho.client.mqttv3.persist.MemoryPersistence;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * MQTT connection of one camera. Each emulated camera has its own client, like a real device.
 */
public final class MqttFramePublisher implements FramePublisher, AutoCloseable {

    private static final Logger log = LoggerFactory.getLogger(MqttFramePublisher.class);

    private final MqttClient client;
    private final int qos;

    private MqttFramePublisher(MqttClient client, int qos) {
        this.client = client;
        this.qos = qos;
    }

    /** Connects, retrying while the broker is unavailable. */
    public static MqttFramePublisher connect(CameraProperties.Mqtt settings, String cameraId)
            throws MqttException, InterruptedException {
        MqttClient client = new MqttClient(settings.brokerUrl(), settings.clientIdPrefix() + "-" + cameraId,
                new MemoryPersistence());
        MqttConnectOptions options = new MqttConnectOptions();
        options.setCleanSession(true);
        options.setAutomaticReconnect(true);
        options.setConnectionTimeout(5);
        while (true) {
            try {
                client.connect(options);
                return new MqttFramePublisher(client, settings.qos());
            } catch (MqttException e) {
                log.warn("Camera {}: broker {} unavailable ({}), retrying in {}",
                        cameraId, settings.brokerUrl(), e.getMessage(), settings.reconnectDelay());
                Thread.sleep(settings.reconnectDelay());
            }
        }
    }

    @Override
    public void publish(String topic, byte[] payload) throws MqttException {
        client.publish(topic, payload, qos, false);
    }

    @Override
    public void close() {
        try {
            if (client.isConnected()) {
                client.disconnect(2_000);
            }
            client.close();
        } catch (MqttException e) {
            log.warn("Error while closing MQTT client: {}", e.getMessage());
        }
    }
}
