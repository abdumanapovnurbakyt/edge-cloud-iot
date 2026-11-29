package kz.enu.edgecloud.cloud;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.time.Duration;
import org.junit.jupiter.api.Test;

class StubCloudModelTest {

    @Test
    void sameImageGivesSameProbability() {
        StubCloudModel model = model(Duration.ZERO);
        byte[] image = {10, 20, 30};

        double p = model.predict(image);

        assertThat(p).isBetween(0.0, 1.0);
        assertThat(model.predict(image.clone())).isEqualTo(p);
    }

    @Test
    void simulatedLatencyDelaysAnswer() {
        StubCloudModel model = model(Duration.ofMillis(50));

        long start = System.nanoTime();
        model.predict(new byte[] {1});
        long elapsedMs = (System.nanoTime() - start) / 1_000_000;

        assertThat(elapsedMs).isGreaterThanOrEqualTo(50);
    }

    @Test
    void rejectsNegativeLatency() {
        assertThatThrownBy(() -> model(Duration.ofMillis(-1))).isInstanceOf(IllegalArgumentException.class);
    }

    private static StubCloudModel model(Duration latency) {
        return new StubCloudModel(new CloudModelProperties("stub", latency, "cloud"));
    }
}
