package kz.enu.edgecloud.cloud;

/**
 * Large classification model of the cloud node.
 */
public interface CloudModel {

    /** Model name reported to the edge node. */
    String name();

    /** Returns the probability of a threat (fire or smoke) for a JPEG image. */
    double predict(byte[] jpeg);
}
