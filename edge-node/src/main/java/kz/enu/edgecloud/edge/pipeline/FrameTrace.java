package kz.enu.edgecloud.edge.pipeline;

import kz.enu.edgecloud.common.BinaryPrediction;
import kz.enu.edgecloud.common.CloudResult;
import kz.enu.edgecloud.common.Decision;
import kz.enu.edgecloud.common.EdgeResult;
import kz.enu.edgecloud.common.Frame;
import kz.enu.edgecloud.common.FrameRecord;
import kz.enu.edgecloud.common.FrameStatus;
import kz.enu.edgecloud.common.ResultSource;

/**
 * Collects timestamps and intermediate results of one frame on its way through the edge node,
 * then turns them into a journal line.
 *
 * <p>Intervals use {@link System#nanoTime()} values (monotonic, only differences make sense);
 * the end-to-end latency uses wall-clock milliseconds because it starts on the camera.
 *
 * <p>Not thread-safe by itself: the pipeline hands a trace from one thread to the next through
 * a queue or an executor, which guarantees that each thread sees the previous writes.
 */
public final class FrameTrace {

    private static final long UNSET = Long.MIN_VALUE;

    private final Frame frame;
    private final long receivedNanos;

    private long dequeuedNanos = UNSET;
    private EdgeResult edge;
    private Decision decision;
    private Integer queueLength;
    private CloudResult cloud;
    private long cloudRoundTripNanos = UNSET;
    private String error;
    private FrameStatus status;
    private long finishedNanos = UNSET;
    private long finishedAtMs = UNSET;

    public FrameTrace(Frame frame, long receivedNanos) {
        this.frame = frame;
        this.receivedNanos = receivedNanos;
    }

    public Frame frame() {
        return frame;
    }

    public void dequeued(long nanos) {
        dequeuedNanos = nanos;
    }

    public void edgeDone(EdgeResult result, Decision policyDecision, int queueLengthAtDecision) {
        edge = result;
        decision = policyDecision;
        queueLength = queueLengthAtDecision;
    }

    public void cloudDone(CloudResult result, long roundTripNanos) {
        cloud = result;
        cloudRoundTripNanos = roundTripNanos;
    }

    public void cloudFailed(String message, long roundTripNanos) {
        error = message;
        cloudRoundTripNanos = roundTripNanos;
    }

    public void finished(long nanos, long wallClockMs) {
        status = FrameStatus.PROCESSED;
        finishedNanos = nanos;
        finishedAtMs = wallClockMs;
    }

    public void dropped() {
        status = FrameStatus.DROPPED;
    }

    public void failed(String message) {
        status = FrameStatus.FAILED;
        error = message;
    }

    public FrameRecord toRecord(String policyName) {
        if (status == null) {
            throw new IllegalStateException("frame " + frame.frameId() + " is not finished yet");
        }
        boolean processed = status == FrameStatus.PROCESSED;
        Integer finalLabel = null;
        ResultSource finalSource = null;
        if (processed) {
            if (decision == Decision.ESCALATE_CLOUD && cloud != null) {
                finalLabel = BinaryPrediction.label(cloud.probability());
                finalSource = ResultSource.CLOUD;
            } else {
                finalLabel = edge.label();
                finalSource = decision == Decision.ESCALATE_CLOUD ? ResultSource.EDGE_FALLBACK : ResultSource.EDGE;
            }
        }

        Double networkMs = null;
        Double cloudInferenceMs = null;
        if (cloudRoundTripNanos != UNSET) {
            double roundTripMs = toMs(cloudRoundTripNanos);
            if (cloud != null) {
                cloudInferenceMs = ms(cloud.inferenceMs());
                networkMs = ms(Math.max(0.0, roundTripMs - cloud.inferenceMs()));
            } else {
                networkMs = ms(roundTripMs); // time spent waiting for a cloud that never answered
            }
        }

        return new FrameRecord(
                frame.frameId(),
                frame.cameraId(),
                frame.groundTruth(),
                frame.jpeg().length,
                frame.capturedAtMs(),
                status,
                policyName,
                queueLength,
                edge == null ? null : prob(edge.probability()),
                edge == null ? null : prob(edge.confidence()),
                decision,
                cloud == null ? null : prob(cloud.probability()),
                finalLabel,
                finalSource,
                error,
                dequeuedNanos == UNSET ? null : ms(toMs(dequeuedNanos - receivedNanos)),
                edge == null ? null : ms(edge.inferenceMs()),
                networkMs,
                cloudInferenceMs,
                processed ? ms(toMs(finishedNanos - receivedNanos)) : null,
                processed ? (double) (finishedAtMs - frame.capturedAtMs()) : null);
    }

    static double toMs(long nanos) {
        return nanos / 1_000_000.0;
    }

    /** Latencies: microsecond precision is enough and keeps the journal compact. */
    private static double ms(double value) {
        return Math.round(value * 1_000.0) / 1_000.0;
    }

    /** Probabilities: six decimals. */
    private static double prob(double value) {
        return Math.round(value * 1_000_000.0) / 1_000_000.0;
    }
}
