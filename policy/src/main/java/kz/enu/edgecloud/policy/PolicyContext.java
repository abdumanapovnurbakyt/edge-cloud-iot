package kz.enu.edgecloud.policy;

/**
 * Features a policy sees when deciding about a frame (raw values, not normalized).
 *
 * @param edgeConfidence  {@code max(p, 1 - p)} of the edge model answer, in [0.5, 1]
 * @param edgeEntropy     binary entropy of the edge answer, bits, in [0, 1]
 * @param edgeQueueLength frames waiting in the edge queue
 * @param rttMs           current edge-to-cloud round trip time, milliseconds
 * @param uplinkMbps      current edge-to-cloud bandwidth, megabits per second
 * @param cloudBudgetUsed share of the cloud budget already spent, in [0, 1]
 */
public record PolicyContext(
        double edgeConfidence,
        double edgeEntropy,
        int edgeQueueLength,
        double rttMs,
        double uplinkMbps,
        double cloudBudgetUsed) {

    /**
     * Context with only edge-side features known. Network and budget features are 0 until
     * they are measured (stage 5).
     */
    public static PolicyContext edgeOnly(double edgeConfidence, double edgeEntropy, int edgeQueueLength) {
        return new PolicyContext(edgeConfidence, edgeEntropy, edgeQueueLength, 0.0, 0.0, 0.0);
    }
}
