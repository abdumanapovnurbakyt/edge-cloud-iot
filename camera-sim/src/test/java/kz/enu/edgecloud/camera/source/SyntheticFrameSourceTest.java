package kz.enu.edgecloud.camera.source;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import javax.imageio.ImageIO;
import org.junit.jupiter.api.Test;

class SyntheticFrameSourceTest {

    private final SyntheticFrameSource source = new SyntheticFrameSource(42, 200, 416, 0.3);

    @Test
    void sameSeedAndIndexGiveSameImage() {
        SourceImage first = source.get(7);
        SourceImage again = new SyntheticFrameSource(42, 200, 416, 0.3).get(7);

        assertThat(again.jpeg()).isEqualTo(first.jpeg());
        assertThat(again.label()).isEqualTo(first.label());
    }

    @Test
    void differentSeedGivesDifferentImage() {
        assertThat(new SyntheticFrameSource(43, 200, 416, 0.3).get(7).jpeg()).isNotEqualTo(source.get(7).jpeg());
    }

    @Test
    void imageIsValidJpegOfConfiguredSize() throws Exception {
        BufferedImage image = ImageIO.read(new ByteArrayInputStream(source.get(0).jpeg()));

        assertThat(image.getWidth()).isEqualTo(416);
        assertThat(image.getHeight()).isEqualTo(416);
    }

    @Test
    void threatRatioIsRespected() {
        long threats = java.util.stream.IntStream.range(0, source.size())
                .filter(i -> source.get(i).label() == 1)
                .count();

        assertThat(threats).isBetween(40L, 80L); // 30% of 200, with sampling noise
    }

    @Test
    void rejectsIndexOutsidePool() {
        assertThatThrownBy(() -> source.get(200)).isInstanceOf(IndexOutOfBoundsException.class);
    }
}
