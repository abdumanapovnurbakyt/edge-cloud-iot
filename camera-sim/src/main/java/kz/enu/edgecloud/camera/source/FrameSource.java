package kz.enu.edgecloud.camera.source;

/**
 * Indexed collection of images the cameras cycle through.
 */
public interface FrameSource {

    int size();

    /** Image at {@code index}, {@code 0 <= index < size()}. The same index always gives the same image. */
    SourceImage get(int index);
}
