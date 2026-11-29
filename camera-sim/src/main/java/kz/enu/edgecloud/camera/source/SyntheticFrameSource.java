package kz.enu.edgecloud.camera.source;

import java.awt.AlphaComposite;
import java.awt.Color;
import java.awt.GradientPaint;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.SplittableRandom;
import java.util.random.RandomGenerator;
import javax.imageio.ImageIO;

/**
 * Generates landscape-like images (sky, ground, random shapes, sensor noise) so the whole stand
 * can run before the D-Fire dataset is downloaded. Threat images get orange "flames" and grey
 * "smoke", but the label is what matters: the stub models do not look at the picture.
 *
 * <p>Every image depends only on {@code (seed, index)}, so runs are reproducible.
 */
public final class SyntheticFrameSource implements FrameSource {

    private final long seed;
    private final int poolSize;
    private final int imageSize;
    private final double threatRatio;

    public SyntheticFrameSource(long seed, int poolSize, int imageSize, double threatRatio) {
        if (poolSize <= 0 || imageSize < 16) {
            throw new IllegalArgumentException("poolSize must be > 0 and imageSize >= 16");
        }
        if (!(threatRatio >= 0.0 && threatRatio <= 1.0)) {
            throw new IllegalArgumentException("threatRatio must be in [0, 1], got " + threatRatio);
        }
        this.seed = seed;
        this.poolSize = poolSize;
        this.imageSize = imageSize;
        this.threatRatio = threatRatio;
    }

    @Override
    public int size() {
        return poolSize;
    }

    @Override
    public SourceImage get(int index) {
        if (index < 0 || index >= poolSize) {
            throw new IndexOutOfBoundsException(index);
        }
        // SplittableRandom mixes its seed well; java.util.Random gives nearly equal first values
        // for neighbouring seeds, which made every image get the same label.
        RandomGenerator random = new SplittableRandom(seed * 0x9E3779B97F4A7C15L + index);
        int label = random.nextDouble() < threatRatio ? 1 : 0;
        BufferedImage image = render(random, label == 1);
        return new SourceImage("synthetic-%05d".formatted(index), encodeJpeg(image), label);
    }

    private BufferedImage render(RandomGenerator random, boolean threat) {
        int s = imageSize;
        BufferedImage image = new BufferedImage(s, s, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = image.createGraphics();
        try {
            int horizon = s / 3 + random.nextInt(s / 3);
            g.setPaint(new GradientPaint(0, 0, shade(random, 110, 160, 220), 0, horizon, shade(random, 190, 210, 230)));
            g.fillRect(0, 0, s, horizon);
            g.setPaint(new GradientPaint(0, horizon, shade(random, 120, 130, 70), 0, s, shade(random, 70, 80, 40)));
            g.fillRect(0, horizon, s, s - horizon);

            for (int i = 0, n = 6 + random.nextInt(10); i < n; i++) { // bushes, trees, rocks
                g.setColor(shade(random, 50 + random.nextInt(60), 70 + random.nextInt(60), 30 + random.nextInt(40)));
                int w = s / 20 + random.nextInt(s / 6);
                g.fillOval(random.nextInt(s), horizon - w / 2 + random.nextInt(s - horizon), w, w / 2 + random.nextInt(w));
            }

            if (threat) {
                int x = s / 8 + random.nextInt(s * 3 / 4);
                int y = horizon + random.nextInt(Math.max(1, s - horizon - s / 8));
                g.setComposite(AlphaComposite.getInstance(AlphaComposite.SRC_OVER, 0.6f));
                for (int i = 0; i < 6; i++) { // smoke column
                    g.setColor(shade(random, 150, 150, 150));
                    int w = s / 8 + random.nextInt(s / 6);
                    g.fillOval(x - w / 2 + random.nextInt(s / 10), y - (i + 1) * s / 12 - w / 2, w, w);
                }
                g.setComposite(AlphaComposite.SrcOver);
                for (int i = 0; i < 8; i++) { // flames
                    g.setColor(i % 2 == 0 ? shade(random, 240, 120, 20) : shade(random, 250, 200, 40));
                    int w = s / 30 + random.nextInt(s / 15);
                    g.fillOval(x - s / 15 + random.nextInt(s / 8), y - w + random.nextInt(s / 20), w, w * 2);
                }
            }
        } finally {
            g.dispose();
        }
        addSensorNoise(image, random);
        return image;
    }

    /** Mild per-pixel noise, so JPEG sizes resemble real photos rather than flat drawings. */
    private static void addSensorNoise(BufferedImage image, RandomGenerator random) {
        for (int y = 0; y < image.getHeight(); y++) {
            for (int x = 0; x < image.getWidth(); x++) {
                int rgb = image.getRGB(x, y);
                int noise = random.nextInt(17) - 8;
                int r = clamp(((rgb >> 16) & 0xFF) + noise);
                int gr = clamp(((rgb >> 8) & 0xFF) + noise);
                int b = clamp((rgb & 0xFF) + noise);
                image.setRGB(x, y, (r << 16) | (gr << 8) | b);
            }
        }
    }

    private static Color shade(RandomGenerator random, int r, int g, int b) {
        int d = random.nextInt(31) - 15;
        return new Color(clamp(r + d), clamp(g + d), clamp(b + d));
    }

    private static int clamp(int v) {
        return Math.max(0, Math.min(255, v));
    }

    private static byte[] encodeJpeg(BufferedImage image) {
        try (ByteArrayOutputStream out = new ByteArrayOutputStream(64 * 1024)) {
            if (!ImageIO.write(image, "jpg", out)) {
                throw new IllegalStateException("no JPEG writer available");
            }
            return out.toByteArray();
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }
}
