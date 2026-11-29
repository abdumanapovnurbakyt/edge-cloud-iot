package kz.enu.edgecloud.camera.publish;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import kz.enu.edgecloud.camera.source.FrameSource;
import kz.enu.edgecloud.camera.source.SourceImage;
import kz.enu.edgecloud.common.Frame;
import org.junit.jupiter.api.Test;

class CameraLoopTest {

    private final ObjectMapper mapper = new ObjectMapper();

    /** Three images labelled 0, 1, 0. */
    private final FrameSource source = new FrameSource() {
        @Override
        public int size() {
            return 3;
        }

        @Override
        public SourceImage get(int index) {
            return new SourceImage("img-" + index, new byte[] {(byte) index}, index % 2);
        }
    };

    @Test
    void publishesConfiguredNumberOfFramesCyclingThroughSource() throws Exception {
        List<String> topics = new ArrayList<>();
        List<Frame> frames = new ArrayList<>();
        FramePublisher publisher = (topic, payload) -> {
            topics.add(topic);
            frames.add(mapper.readValue(payload, Frame.class));
        };

        CameraLoop camera = new CameraLoop("cam-02", 2, source, 4, 1000.0, Duration.ZERO, publisher, mapper);
        camera.run();

        assertThat(camera.published()).isEqualTo(4);
        assertThat(camera.failed()).isZero();
        assertThat(topics).containsOnly("cameras/cam-02/frames");
        assertThat(frames).extracting(Frame::frameId)
                .containsExactly("cam-02-000001", "cam-02-000002", "cam-02-000003", "cam-02-000004");
        // offset 2: images 2, 0, 1, 2
        assertThat(frames).extracting(f -> (int) f.jpeg()[0]).containsExactly(2, 0, 1, 2);
        assertThat(frames).extracting(Frame::groundTruth).containsExactly(0, 0, 1, 0);
    }

    @Test
    void keepsPublishingWhenSomeFramesFail() {
        int[] calls = {0};
        FramePublisher flaky = (topic, payload) -> {
            if (calls[0]++ == 1) {
                throw new IllegalStateException("broker hiccup");
            }
        };

        CameraLoop camera = new CameraLoop("cam-01", 0, source, 3, 1000.0, Duration.ZERO, flaky, mapper);
        camera.run();

        assertThat(camera.published()).isEqualTo(2);
        assertThat(camera.failed()).isEqualTo(1);
    }

    @Test
    void holdsTheConfiguredRate() {
        CameraLoop camera = new CameraLoop("cam-01", 0, source, 5, 50.0, Duration.ZERO, (t, p) -> { }, mapper);

        long start = System.nanoTime();
        camera.run();
        long elapsedMs = (System.nanoTime() - start) / 1_000_000;

        // 5 frames at 50 fps: first at t=0, last at t=80 ms
        assertThat(elapsedMs).isBetween(75L, 400L);
    }
}
