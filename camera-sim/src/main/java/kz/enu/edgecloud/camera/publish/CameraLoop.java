package kz.enu.edgecloud.camera.publish;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.time.Duration;
import kz.enu.edgecloud.camera.source.FrameSource;
import kz.enu.edgecloud.camera.source.SourceImage;
import kz.enu.edgecloud.common.Frame;
import kz.enu.edgecloud.common.Topics;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * One emulated camera: publishes a frame every {@code 1 / fps} seconds.
 *
 * <p>The schedule is drift-free: the next deadline is computed from the previous deadline,
 * not from the moment the previous publish finished, so slow publishes do not lower the rate.
 */
public final class CameraLoop implements Runnable {

    private static final Logger log = LoggerFactory.getLogger(CameraLoop.class);

    private final String cameraId;
    private final int offset;
    private final FrameSource source;
    private final int frames;
    private final long periodNanos;
    private final long startDelayNanos;
    private final FramePublisher publisher;
    private final ObjectMapper mapper;

    private volatile int published;
    private volatile int failed;

    /**
     * @param offset     index of the first image in the source, so cameras show different images
     * @param frames     frames to publish; 0 means endless
     * @param startDelay shift of the first frame, so cameras do not all publish at the same instant
     */
    public CameraLoop(String cameraId, int offset, FrameSource source, int frames, double fps, Duration startDelay,
                      FramePublisher publisher, ObjectMapper mapper) {
        this.cameraId = cameraId;
        this.offset = offset;
        this.source = source;
        this.frames = frames;
        this.periodNanos = Math.round(1_000_000_000.0 / fps);
        this.startDelayNanos = startDelay.toNanos();
        this.publisher = publisher;
        this.mapper = mapper;
    }

    @Override
    public void run() {
        String topic = Topics.frames(cameraId);
        long deadline = System.nanoTime() + startDelayNanos;
        for (int n = 0; frames == 0 || n < frames; n++) {
            if (!sleepUntil(deadline)) {
                break;
            }
            SourceImage image = source.get(Math.floorMod(offset + n, source.size()));
            Frame frame = new Frame("%s-%06d".formatted(cameraId, n + 1), cameraId, System.currentTimeMillis(),
                    image.label(), image.jpeg());
            try {
                publisher.publish(topic, mapper.writeValueAsBytes(frame));
                published++;
            } catch (Exception e) {
                failed++;
                log.warn("Camera {}: frame {} not published: {}", cameraId, frame.frameId(), e.getMessage());
            }
            deadline += periodNanos;
        }
        log.info("Camera {} finished: {} published, {} failed", cameraId, published, failed);
    }

    public String cameraId() {
        return cameraId;
    }

    public int published() {
        return published;
    }

    public int failed() {
        return failed;
    }

    private static boolean sleepUntil(long deadline) {
        long wait = deadline - System.nanoTime();
        if (wait <= 0) {
            return true;
        }
        try {
            Thread.sleep(Duration.ofNanos(wait));
            return true;
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            return false;
        }
    }
}
