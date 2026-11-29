package kz.enu.edgecloud.edge.mqtt;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.IOException;
import kz.enu.edgecloud.common.Frame;
import kz.enu.edgecloud.edge.EdgeProperties;
import kz.enu.edgecloud.edge.pipeline.EdgePipeline;
import org.eclipse.paho.client.mqttv3.IMqttDeliveryToken;
import org.eclipse.paho.client.mqttv3.MqttCallbackExtended;
import org.eclipse.paho.client.mqttv3.MqttClient;
import org.eclipse.paho.client.mqttv3.MqttConnectOptions;
import org.eclipse.paho.client.mqttv3.MqttException;
import org.eclipse.paho.client.mqttv3.MqttMessage;
import org.eclipse.paho.client.mqttv3.persist.MemoryPersistence;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.context.SmartLifecycle;

/**
 * Subscribes to camera frames and hands them to the {@link EdgePipeline}.
 *
 * <p>Connects in a background thread and retries until the broker is reachable, so the node
 * starts even if Mosquitto is not up yet. The health check reports UP only once subscribed.
 */
public final class MqttFrameSubscriber implements SmartLifecycle, MqttCallbackExtended {

    private static final Logger log = LoggerFactory.getLogger(MqttFrameSubscriber.class);

    private final EdgeProperties.Mqtt settings;
    private final ObjectMapper mapper;
    private final EdgePipeline pipeline;

    private MqttClient client;
    private Thread connector;
    private volatile boolean running;
    private volatile boolean subscribed;

    public MqttFrameSubscriber(EdgeProperties.Mqtt settings, ObjectMapper mapper, EdgePipeline pipeline) {
        this.settings = settings;
        this.mapper = mapper;
        this.pipeline = pipeline;
    }

    public boolean isSubscribed() {
        return client != null && client.isConnected() && subscribed;
    }

    public String brokerUrl() {
        return settings.brokerUrl();
    }

    @Override
    public void start() {
        try {
            client = new MqttClient(settings.brokerUrl(), settings.clientId(), new MemoryPersistence());
        } catch (MqttException e) {
            throw new IllegalStateException("invalid MQTT settings: " + settings, e);
        }
        client.setCallback(this);
        running = true;
        connector = Thread.ofPlatform().name("mqtt-connector").daemon().start(this::connectUntilSubscribed);
    }

    private void connectUntilSubscribed() {
        MqttConnectOptions options = new MqttConnectOptions();
        options.setCleanSession(true);
        options.setAutomaticReconnect(true); // after the first successful connect Paho reconnects by itself
        options.setConnectionTimeout(5);
        options.setKeepAliveInterval(30);
        options.setMaxInflight(100);
        while (running && !client.isConnected()) {
            try {
                client.connect(options);
                subscribe();
            } catch (MqttException e) {
                log.warn("MQTT broker {} unavailable ({}), retrying in {}",
                        settings.brokerUrl(), e.getMessage(), settings.reconnectDelay());
                try {
                    Thread.sleep(settings.reconnectDelay());
                } catch (InterruptedException interrupted) {
                    return;
                }
            }
        }
    }

    private void subscribe() throws MqttException {
        client.subscribe(settings.topicFilter(), settings.qos());
        subscribed = true;
        log.info("Subscribed to {} on {} (QoS {})", settings.topicFilter(), settings.brokerUrl(), settings.qos());
    }

    @Override
    public void connectComplete(boolean reconnect, String serverUri) {
        if (reconnect) {
            // Blocking calls are not allowed on Paho callback threads, so resubscribe elsewhere.
            Thread.ofPlatform().name("mqtt-resubscribe").daemon().start(() -> {
                try {
                    subscribe();
                } catch (MqttException e) {
                    log.error("Resubscribe after reconnect failed", e);
                }
            });
        }
    }

    @Override
    public void connectionLost(Throwable cause) {
        subscribed = false;
        log.warn("MQTT connection lost: {}", cause.getMessage());
    }

    /** Runs on the Paho thread: must be fast and must never throw, or Paho drops the connection. */
    @Override
    public void messageArrived(String topic, MqttMessage message) {
        try {
            Frame frame = mapper.readValue(message.getPayload(), Frame.class);
            pipeline.submit(frame);
        } catch (IOException | RuntimeException e) {
            log.warn("Ignoring invalid message on {}: {}", topic, e.getMessage());
        }
    }

    @Override
    public void deliveryComplete(IMqttDeliveryToken token) {
        // the edge node does not publish
    }

    @Override
    public void stop() {
        running = false;
        subscribed = false;
        if (connector != null) {
            connector.interrupt();
        }
        if (client == null) {
            return;
        }
        try {
            if (client.isConnected()) {
                client.disconnect(2_000);
            }
            client.close();
        } catch (MqttException e) {
            log.warn("Error while closing MQTT client: {}", e.getMessage());
        }
    }

    @Override
    public boolean isRunning() {
        return running;
    }
}
