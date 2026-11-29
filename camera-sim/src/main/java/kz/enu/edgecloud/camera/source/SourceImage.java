package kz.enu.edgecloud.camera.source;

/**
 * An image with its dataset label.
 *
 * @param name  file name or synthetic identifier
 * @param jpeg  encoded JPEG
 * @param label 1 = fire or smoke, 0 = no threat, {@code null} = unknown
 */
public record SourceImage(String name, byte[] jpeg, Integer label) {

    @Override
    public String toString() {
        return "SourceImage[name=%s, jpeg=%d bytes, label=%s]".formatted(name, jpeg.length, label);
    }
}
