package kz.enu.edgecloud.common;

/**
 * One line of the per-frame journal (JSONL). The structure is flat on purpose:
 * {@code pandas.read_json(path, lines=True)} turns it into a table without extra steps.
 *
 * <p>Fields that do not apply to a frame are {@code null}: for example, network and cloud
 * latencies exist only for escalated frames, and a dropped frame has no edge answer.
 *
 * @param frameId          frame identifier
 * @param cameraId         camera identifier
 * @param groundTruth      dataset label (1 = threat, 0 = no threat), {@code null} if unknown
 * @param payloadBytes     size of the JPEG image, bytes
 * @param capturedAtMs     capture time on the camera, epoch milliseconds
 * @param status           what happened to the frame
 * @param policy           name of the offloading policy
 * @param queueLength      edge queue length when the policy made its decision
 * @param edgeProbability  edge model probability of a threat
 * @param edgeConfidence   {@code max(p, 1 - p)} of the edge answer
 * @param decision         policy decision
 * @param cloudProbability cloud model probability of a threat
 * @param finalLabel       final answer (1 = threat, 0 = no threat)
 * @param finalSource      where the final answer came from
 * @param error            cloud error (for {@link ResultSource#EDGE_FALLBACK}) or processing error
 * @param queueMs          time in the edge queue
 * @param edgeInferenceMs  edge model inference time
 * @param networkMs        edge-to-cloud round trip minus cloud inference time
 * @param cloudInferenceMs cloud model inference time reported by the cloud node
 * @param edgeTotalMs      from arrival on the edge node to the final answer
 * @param endToEndMs       from capture on the camera to the final answer (wall clock)
 */
public record FrameRecord(
        String frameId,
        String cameraId,
        Integer groundTruth,
        int payloadBytes,
        long capturedAtMs,
        FrameStatus status,
        String policy,
        Integer queueLength,
        Double edgeProbability,
        Double edgeConfidence,
        Decision decision,
        Double cloudProbability,
        Integer finalLabel,
        ResultSource finalSource,
        String error,
        Double queueMs,
        Double edgeInferenceMs,
        Double networkMs,
        Double cloudInferenceMs,
        Double edgeTotalMs,
        Double endToEndMs) {
}
