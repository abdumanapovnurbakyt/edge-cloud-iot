package kz.enu.edgecloud.common;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.Test;

class FrameTest {

    @Test
    void framesWithEqualImageBytesAreEqual() {
        Frame a = new Frame("cam-01-000001", "cam-01", 1000L, 1, new byte[] {1, 2, 3});
        Frame b = new Frame("cam-01-000001", "cam-01", 1000L, 1, new byte[] {1, 2, 3});

        assertThat(a).isEqualTo(b).hasSameHashCodeAs(b);
    }

    @Test
    void toStringShowsImageSizeInsteadOfBytes() {
        Frame frame = new Frame("f", "cam-01", 0L, null, new byte[10]);

        assertThat(frame.toString()).contains("jpeg=10 bytes");
    }

    @Test
    void rejectsGroundTruthOtherThanZeroOrOne() {
        assertThatThrownBy(() -> new Frame("f", "cam-01", 0L, 2, new byte[0]))
                .isInstanceOf(IllegalArgumentException.class);
    }
}
