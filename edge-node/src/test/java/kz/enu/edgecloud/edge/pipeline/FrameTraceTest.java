package kz.enu.edgecloud.edge.pipeline;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import kz.enu.edgecloud.common.CloudResult;
import kz.enu.edgecloud.common.Decision;
import kz.enu.edgecloud.common.EdgeResult;
import kz.enu.edgecloud.common.Frame;
import kz.enu.edgecloud.common.FrameRecord;
import kz.enu.edgecloud.common.FrameStatus;
import kz.enu.edgecloud.common.ResultSource;
import org.junit.jupiter.api.Test;

class FrameTraceTest {

    private static final long MS = 1_000_000L;
    private static final Frame FRAME = new Frame("cam-01-000001", "cam-01", 10_000L, 1, new byte[1234]);

    @Test
    void acceptedFrameHasEdgeLatenciesOnly() {
        FrameTrace trace = new FrameTrace(FRAME, 0);
        trace.dequeued(2 * MS);
        trace.edgeDone(new EdgeResult(0.9, 30.0), Decision.ACCEPT_EDGE, 3);
        trace.finished(40 * MS, 10_100L);

        FrameRecord record = trace.toRecord("THRESHOLD(0.80)");

        assertThat(record.status()).isEqualTo(FrameStatus.PROCESSED);
        assertThat(record.policy()).isEqualTo("THRESHOLD(0.80)");
        assertThat(record.payloadBytes()).isEqualTo(1234);
        assertThat(record.queueLength()).isEqualTo(3);
        assertThat(record.edgeConfidence()).isEqualTo(0.9);
        assertThat(record.finalLabel()).isEqualTo(1);
        assertThat(record.finalSource()).isEqualTo(ResultSource.EDGE);
        assertThat(record.queueMs()).isEqualTo(2.0);
        assertThat(record.edgeInferenceMs()).isEqualTo(30.0);
        assertThat(record.edgeTotalMs()).isEqualTo(40.0);
        assertThat(record.endToEndMs()).isEqualTo(100.0);
        assertThat(record.networkMs()).isNull();
        assertThat(record.cloudInferenceMs()).isNull();
        assertThat(record.cloudProbability()).isNull();
    }

    @Test
    void escalatedFrameSplitsRoundTripIntoNetworkAndCloudInference() {
        FrameTrace trace = new FrameTrace(FRAME, 0);
        trace.dequeued(1 * MS);
        trace.edgeDone(new EdgeResult(0.6, 30.0), Decision.ESCALATE_CLOUD, 0);
        trace.cloudDone(new CloudResult("cam-01-000001", 0.2, 20.0, "stub"), 50 * MS);
        trace.finished(85 * MS, 10_090L);

        FrameRecord record = trace.toRecord("p");

        assertThat(record.finalSource()).isEqualTo(ResultSource.CLOUD);
        assertThat(record.finalLabel()).isZero();
        assertThat(record.cloudProbability()).isEqualTo(0.2);
        assertThat(record.cloudInferenceMs()).isEqualTo(20.0);
        assertThat(record.networkMs()).isEqualTo(30.0);
        assertThat(record.edgeTotalMs()).isEqualTo(85.0);
        assertThat(record.error()).isNull();
    }

    @Test
    void failedCloudFallsBackToEdgeAnswer() {
        FrameTrace trace = new FrameTrace(FRAME, 0);
        trace.dequeued(0);
        trace.edgeDone(new EdgeResult(0.6, 30.0), Decision.ESCALATE_CLOUD, 0);
        trace.cloudFailed("ResourceAccessException: timeout", 2_000 * MS);
        trace.finished(2_031 * MS, 12_031L);

        FrameRecord record = trace.toRecord("p");

        assertThat(record.finalSource()).isEqualTo(ResultSource.EDGE_FALLBACK);
        assertThat(record.finalLabel()).isEqualTo(1);
        assertThat(record.error()).contains("timeout");
        assertThat(record.networkMs()).isEqualTo(2000.0);
        assertThat(record.cloudInferenceMs()).isNull();
    }

    @Test
    void droppedFrameHasNoAnswerAndNoLatencies() {
        FrameTrace trace = new FrameTrace(FRAME, 0);
        trace.dropped();

        FrameRecord record = trace.toRecord("p");

        assertThat(record.status()).isEqualTo(FrameStatus.DROPPED);
        assertThat(record.decision()).isNull();
        assertThat(record.finalLabel()).isNull();
        assertThat(record.queueMs()).isNull();
        assertThat(record.edgeTotalMs()).isNull();
        assertThat(record.groundTruth()).isEqualTo(1);
    }

    @Test
    void unfinishedTraceCannotBeRecorded() {
        assertThatThrownBy(() -> new FrameTrace(FRAME, 0).toRecord("p")).isInstanceOf(IllegalStateException.class);
    }
}
