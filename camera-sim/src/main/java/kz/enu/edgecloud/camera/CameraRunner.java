package kz.enu.edgecloud.camera;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import kz.enu.edgecloud.camera.publish.CameraLoop;
import kz.enu.edgecloud.camera.publish.MqttFramePublisher;
import kz.enu.edgecloud.camera.source.FolderFrameSource;
import kz.enu.edgecloud.camera.source.FrameSource;
import kz.enu.edgecloud.camera.source.SyntheticFrameSource;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.boot.ApplicationArguments;
import org.springframework.boot.ApplicationRunner;
import org.springframework.boot.ExitCodeGenerator;
import org.springframework.boot.autoconfigure.condition.ConditionalOnProperty;
import org.springframework.stereotype.Component;

/**
 * Starts all cameras on application startup and waits until they finish.
 * The process exit code is 1 if any frame could not be published.
 */
@Component
@ConditionalOnProperty(prefix = "camera", name = "autostart", havingValue = "true", matchIfMissing = true)
class CameraRunner implements ApplicationRunner, ExitCodeGenerator {

    private static final Logger log = LoggerFactory.getLogger(CameraRunner.class);

    private final CameraProperties properties;
    private final ObjectMapper mapper;
    private int failedFrames;

    CameraRunner(CameraProperties properties, ObjectMapper mapper) {
        this.properties = properties;
        this.mapper = mapper;
    }

    @Override
    public void run(ApplicationArguments args) throws Exception {
        FrameSource source = createSource();
        int count = properties.count();
        long periodNanos = Math.round(1_000_000_000.0 / properties.fps());
        log.info("Starting {} camera(s): {} fps, {} frames each, source {} ({} images), seed {}",
                count, properties.fps(),
                properties.framesPerCamera() == 0 ? "endless" : properties.framesPerCamera(),
                properties.source(), source.size(), properties.seed());

        List<MqttFramePublisher> publishers = new ArrayList<>();
        List<CameraLoop> cameras = new ArrayList<>();
        List<Thread> threads = new ArrayList<>();
        try {
            for (int i = 0; i < count; i++) {
                String cameraId = "cam-%02d".formatted(i + 1);
                MqttFramePublisher publisher = MqttFramePublisher.connect(properties.mqtt(), cameraId);
                publishers.add(publisher);
                CameraLoop camera = new CameraLoop(cameraId,
                        (int) ((long) i * source.size() / count),
                        source,
                        properties.framesPerCamera(),
                        properties.fps(),
                        Duration.ofNanos(periodNanos * i / count),
                        publisher,
                        mapper);
                cameras.add(camera);
            }
            for (CameraLoop camera : cameras) {
                threads.add(Thread.ofPlatform().name("camera-" + camera.cameraId()).start(camera));
            }
            for (Thread thread : threads) {
                thread.join();
            }
        } finally {
            publishers.forEach(MqttFramePublisher::close);
        }

        int published = cameras.stream().mapToInt(CameraLoop::published).sum();
        failedFrames = cameras.stream().mapToInt(CameraLoop::failed).sum();
        log.info("All cameras finished: {} frames published, {} failed", published, failedFrames);
    }

    @Override
    public int getExitCode() {
        return failedFrames == 0 ? 0 : 1;
    }

    private FrameSource createSource() {
        return switch (properties.source()) {
            case SYNTHETIC -> {
                CameraProperties.Synthetic s = properties.synthetic();
                yield new SyntheticFrameSource(properties.seed(), s.poolSize(), s.imageSize(), s.threatRatio());
            }
            case FOLDER -> {
                CameraProperties.Folder f = properties.folder();
                if (f == null || f.path() == null) {
                    throw new IllegalStateException("camera.folder.path is required for source FOLDER");
                }
                yield new FolderFrameSource(f.path(), f.shuffle(), properties.seed());
            }
        };
    }
}
