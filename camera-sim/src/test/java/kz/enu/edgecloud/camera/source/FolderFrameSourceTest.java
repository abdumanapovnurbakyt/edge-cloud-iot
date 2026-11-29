package kz.enu.edgecloud.camera.source;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.stream.IntStream;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class FolderFrameSourceTest {

    @TempDir
    Path split;

    @BeforeEach
    void createDFireLikeSplit() throws Exception {
        Files.createDirectories(split.resolve("images"));
        Files.createDirectories(split.resolve("labels"));
        image("fire.jpg", new byte[] {1});
        image("smoke.jpg", new byte[] {2});
        image("clear.jpg", new byte[] {3});
        image("unlabelled.jpeg", new byte[] {4});
        Files.writeString(split.resolve("images/notes.txt"), "not an image");
        Files.writeString(split.resolve("labels/fire.txt"), "1 0.5 0.5 0.2 0.2\n");
        Files.writeString(split.resolve("labels/smoke.txt"), "0 0.3 0.3 0.1 0.1\n");
        Files.writeString(split.resolve("labels/clear.txt"), "");
    }

    @Test
    void readsImagesSortedByNameWithYoloLabels() {
        FolderFrameSource source = new FolderFrameSource(split, false, 0);

        assertThat(names(source)).containsExactly("clear.jpg", "fire.jpg", "smoke.jpg", "unlabelled.jpeg");
        assertThat(source.get(0).label()).isZero();
        assertThat(source.get(1).label()).isEqualTo(1);
        assertThat(source.get(2).label()).isEqualTo(1);
        assertThat(source.get(3).label()).isNull();
        assertThat(source.get(1).jpeg()).containsExactly(1);
    }

    @Test
    void shuffleIsReproducibleWithSeed() {
        List<String> first = names(new FolderFrameSource(split, true, 42));
        List<String> again = names(new FolderFrameSource(split, true, 42));

        assertThat(again).isEqualTo(first).containsExactlyInAnyOrder(
                "clear.jpg", "fire.jpg", "smoke.jpg", "unlabelled.jpeg");
    }

    @Test
    void worksWithPlainFolderOfImages() {
        FolderFrameSource source = new FolderFrameSource(split.resolve("images"), false, 0);

        assertThat(source.size()).isEqualTo(4);
        assertThat(source.get(0).label()).isNull();
    }

    @Test
    void rejectsFolderWithoutImages() {
        assertThatThrownBy(() -> new FolderFrameSource(split.resolve("labels"), false, 0))
                .isInstanceOf(IllegalArgumentException.class);
    }

    private void image(String name, byte[] bytes) throws Exception {
        Files.write(split.resolve("images").resolve(name), bytes);
    }

    private static List<String> names(FrameSource source) {
        return IntStream.range(0, source.size()).mapToObj(i -> source.get(i).name()).toList();
    }
}
