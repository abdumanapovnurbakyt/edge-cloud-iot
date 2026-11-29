package kz.enu.edgecloud.common;

/**
 * Helpers for a binary classifier output given as the probability of the positive class (threat).
 */
public final class BinaryPrediction {

    private BinaryPrediction() {
    }

    /** Predicted label: 1 (threat) when {@code p >= 0.5}, otherwise 0. */
    public static int label(double p) {
        requireProbability(p);
        return p >= 0.5 ? 1 : 0;
    }

    /** Confidence of the predicted label: {@code max(p, 1 - p)}, in [0.5, 1]. */
    public static double confidence(double p) {
        requireProbability(p);
        return Math.max(p, 1.0 - p);
    }

    /** Binary entropy in bits: 0 for a certain answer, 1 for {@code p = 0.5}. */
    public static double entropy(double p) {
        requireProbability(p);
        if (p == 0.0 || p == 1.0) {
            return 0.0;
        }
        return -(p * log2(p) + (1.0 - p) * log2(1.0 - p));
    }

    static double requireProbability(double p) {
        if (!(p >= 0.0 && p <= 1.0)) {
            throw new IllegalArgumentException("probability must be in [0, 1], got " + p);
        }
        return p;
    }

    private static double log2(double x) {
        return Math.log(x) / Math.log(2.0);
    }
}
