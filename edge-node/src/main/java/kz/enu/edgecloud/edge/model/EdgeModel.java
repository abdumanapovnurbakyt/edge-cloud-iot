package kz.enu.edgecloud.edge.model;

/**
 * Lightweight classification model of the edge node.
 */
@FunctionalInterface
public interface EdgeModel {

    /** Returns the probability of a threat (fire or smoke) for a JPEG image. */
    double predict(byte[] jpeg);
}
