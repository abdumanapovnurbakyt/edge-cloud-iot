package kz.enu.edgecloud.camera.source;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.stream.Stream;

/**
 * Images from a folder laid out like a D-Fire split:
 * <pre>
 * test/
 *   images/AoF00001.jpg
 *   labels/AoF00001.txt   (YOLO boxes; empty file = no fire and no smoke)
 * </pre>
 * Label: 1 if the label file has at least one box (fire or smoke), 0 if it is empty,
 * {@code null} if there is no label file. A plain folder of JPEGs without {@code images/}
 * also works (labels are then unknown). Images are read lazily, the dataset is not kept in memory.
 */
public final class FolderFrameSource implements FrameSource {

    private final List<Path> images;
    private final Path labelsDir;

    public FolderFrameSource(Path root, boolean shuffle, long seed) {
        Path imagesDir = Files.isDirectory(root.resolve("images")) ? root.resolve("images") : root;
        this.labelsDir = root.resolve("labels");
        List<Path> found = listJpegs(imagesDir);
        if (found.isEmpty()) {
            throw new IllegalArgumentException("no .jpg/.jpeg images in " + imagesDir.toAbsolutePath());
        }
        if (shuffle) {
            Collections.shuffle(found, new Random(seed));
        }
        this.images = List.copyOf(found);
    }

    @Override
    public int size() {
        return images.size();
    }

    @Override
    public SourceImage get(int index) {
        Path image = images.get(index);
        String fileName = image.getFileName().toString();
        try {
            return new SourceImage(fileName, Files.readAllBytes(image), readLabel(stem(fileName)));
        } catch (IOException e) {
            throw new UncheckedIOException("cannot read " + image, e);
        }
    }

    private Integer readLabel(String stem) throws IOException {
        Path labelFile = labelsDir.resolve(stem + ".txt");
        if (!Files.isRegularFile(labelFile)) {
            return null;
        }
        return Files.readString(labelFile, StandardCharsets.UTF_8).isBlank() ? 0 : 1;
    }

    private static List<Path> listJpegs(Path dir) {
        if (!Files.isDirectory(dir)) {
            throw new IllegalArgumentException("not a directory: " + dir.toAbsolutePath());
        }
        try (Stream<Path> files = Files.list(dir)) {
            // Sort by file name explicitly: Path ordering differs between Windows and Linux.
            return files.filter(Files::isRegularFile)
                    .filter(p -> {
                        String name = p.getFileName().toString().toLowerCase(Locale.ROOT);
                        return name.endsWith(".jpg") || name.endsWith(".jpeg");
                    })
                    .sorted(Comparator.comparing(p -> p.getFileName().toString()))
                    .collect(ArrayList::new, ArrayList::add, ArrayList::addAll);
        } catch (IOException e) {
            throw new UncheckedIOException("cannot list " + dir, e);
        }
    }

    private static String stem(String fileName) {
        int dot = fileName.lastIndexOf('.');
        return dot < 0 ? fileName : fileName.substring(0, dot);
    }
}
