package kz.enu.edgecloud.edge.pipeline;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.fail;

import java.time.Duration;
import java.util.List;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import kz.enu.edgecloud.common.CloudResult;
import kz.enu.edgecloud.common.Decision;
import kz.enu.edgecloud.common.Frame;
import kz.enu.edgecloud.common.FrameRecord;
import kz.enu.edgecloud.common.FrameStatus;
import kz.enu.edgecloud.common.ResultSource;
import kz.enu.edgecloud.edge.cloud.CloudClient;
import kz.enu.edgecloud.edge.journal.FrameJournal;
import kz.enu.edgecloud.edge.model.EdgeModel;
import kz.enu.edgecloud.policy.ThresholdPolicy;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

class EdgePipelineTest {

    private final InMemoryJournal journal = new InMemoryJournal();
    private final AtomicInteger cloudCalls = new AtomicInteger();
    private EdgePipeline pipeline;

    @AfterEach
    void stopPipeline() throws InterruptedException {
        if (pipeline != null) {
            pipeline.close();
        }
    }

    @Test
    void confidentEdgeAnswerIsAcceptedWithoutCloud() {
        pipeline = start(jpeg -> 0.95, failingCloud(), 10);

        pipeline.submit(frame(1));

        FrameRecord record = journal.await(1).getFirst();
        assertThat(record.status()).isEqualTo(FrameStatus.PROCESSED);
        assertThat(record.decision()).isEqualTo(Decision.ACCEPT_EDGE);
        assertThat(record.finalSource()).isEqualTo(ResultSource.EDGE);
        assertThat(record.finalLabel()).isEqualTo(1);
        assertThat(record.queueMs()).isNotNull();
        assertThat(record.edgeTotalMs()).isNotNull();
        assertThat(cloudCalls).hasValue(0);
    }

    @Test
    void uncertainFrameIsEscalatedAndCloudAnswerWins() {
        pipeline = start(jpeg -> 0.6, (id, jpeg) -> {
            cloudCalls.incrementAndGet();
            return new CloudResult(id, 0.1, 5.0, "test");
        }, 10);

        pipeline.submit(frame(1));

        FrameRecord record = journal.await(1).getFirst();
        assertThat(record.decision()).isEqualTo(Decision.ESCALATE_CLOUD);
        assertThat(record.finalSource()).isEqualTo(ResultSource.CLOUD);
        assertThat(record.finalLabel()).isZero();
        assertThat(record.cloudInferenceMs()).isEqualTo(5.0);
        assertThat(record.networkMs()).isNotNull();
        assertThat(cloudCalls).hasValue(1);
    }

    @Test
    void cloudFailureFallsBackToEdgeAnswer() {
        pipeline = start(jpeg -> 0.6, failingCloud(), 10);

        pipeline.submit(frame(1));

        FrameRecord record = journal.await(1).getFirst();
        assertThat(record.status()).isEqualTo(FrameStatus.PROCESSED);
        assertThat(record.finalSource()).isEqualTo(ResultSource.EDGE_FALLBACK);
        assertThat(record.finalLabel()).isEqualTo(1);
        assertThat(record.error()).contains("cloud is down");
    }

    @Test
    void frameIsDroppedWhenQueueIsFull() throws InterruptedException {
        CountDownLatch inferenceStarted = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        EdgeModel blockingModel = jpeg -> {
            inferenceStarted.countDown();
            await(release);
            return 0.95;
        };
        pipeline = start(blockingModel, failingCloud(), 1);

        assertThat(pipeline.submit(frame(1))).isTrue();          // taken by the inference thread
        assertThat(inferenceStarted.await(5, TimeUnit.SECONDS)).isTrue();
        assertThat(pipeline.submit(frame(2))).isTrue();          // waits in the queue (capacity 1)
        assertThat(pipeline.submit(frame(3))).isFalse();         // no room left
        release.countDown();

        List<FrameRecord> records = journal.await(3);
        assertThat(records).filteredOn(r -> r.status() == FrameStatus.DROPPED)
                .extracting(FrameRecord::frameId)
                .containsExactly("cam-01-000003");
        assertThat(records).filteredOn(r -> r.status() == FrameStatus.PROCESSED).hasSize(2);
    }

    @Test
    void modelErrorIsRecordedAsFailedFrame() {
        pipeline = start(jpeg -> {
            throw new IllegalStateException("broken model");
        }, failingCloud(), 10);

        pipeline.submit(frame(1));

        FrameRecord record = journal.await(1).getFirst();
        assertThat(record.status()).isEqualTo(FrameStatus.FAILED);
        assertThat(record.error()).contains("broken model");
    }

    private EdgePipeline start(EdgeModel model, CloudClient cloud, int queueCapacity) {
        EdgePipeline p = new EdgePipeline(model, new ThresholdPolicy(0.8), cloud, journal, queueCapacity, 1, 2);
        p.start();
        return p;
    }

    private CloudClient failingCloud() {
        return (id, jpeg) -> {
            cloudCalls.incrementAndGet();
            throw new IllegalStateException("cloud is down");
        };
    }

    private static Frame frame(int n) {
        return new Frame("cam-01-%06d".formatted(n), "cam-01", System.currentTimeMillis(), 1, new byte[] {(byte) n});
    }

    private static void await(CountDownLatch latch) {
        try {
            latch.await(5, TimeUnit.SECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
        }
    }

    /** Journal that keeps records in memory and lets a test wait for them. */
    private static final class InMemoryJournal implements FrameJournal {

        private final List<FrameRecord> records = new CopyOnWriteArrayList<>();

        @Override
        public void append(FrameRecord record) {
            records.add(record);
        }

        List<FrameRecord> await(int count) {
            long deadline = System.nanoTime() + Duration.ofSeconds(5).toNanos();
            while (records.size() < count) {
                if (System.nanoTime() > deadline) {
                    fail("expected %d journal records, got %d", count, records.size());
                }
                Thread.onSpinWait();
            }
            return List.copyOf(records);
        }
    }
}
