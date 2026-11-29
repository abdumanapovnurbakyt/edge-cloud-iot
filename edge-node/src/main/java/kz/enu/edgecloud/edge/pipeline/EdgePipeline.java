package kz.enu.edgecloud.edge.pipeline;

import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import kz.enu.edgecloud.common.CloudResult;
import kz.enu.edgecloud.common.Decision;
import kz.enu.edgecloud.common.EdgeResult;
import kz.enu.edgecloud.common.Frame;
import kz.enu.edgecloud.edge.cloud.CloudClient;
import kz.enu.edgecloud.edge.journal.FrameJournal;
import kz.enu.edgecloud.edge.model.EdgeModel;
import kz.enu.edgecloud.policy.OffloadingPolicy;
import kz.enu.edgecloud.policy.PolicyContext;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Processing of frames on the edge node (producer–consumer):
 * <ol>
 *   <li>the MQTT thread calls {@link #submit(Frame)}, which only puts the frame into a bounded queue;</li>
 *   <li>inference threads take frames from the queue, run the edge model and ask the policy;</li>
 *   <li>escalated frames go to a separate pool of cloud threads, so a slow network does not
 *       stop inference of the next frames;</li>
 *   <li>every frame ends as one journal line: processed, dropped (queue full) or failed.</li>
 * </ol>
 */
public final class EdgePipeline implements AutoCloseable {

    private static final Logger log = LoggerFactory.getLogger(EdgePipeline.class);

    private final EdgeModel model;
    private final OffloadingPolicy policy;
    private final CloudClient cloud;
    private final FrameJournal journal;
    private final BlockingQueue<FrameTrace> queue;
    private final int inferenceThreads;
    private final ExecutorService inferenceWorkers;
    private final ExecutorService cloudWorkers;
    private volatile boolean running;

    public EdgePipeline(EdgeModel model, OffloadingPolicy policy, CloudClient cloud, FrameJournal journal,
                        int queueCapacity, int inferenceThreads, int cloudMaxConcurrency) {
        this.model = model;
        this.policy = policy;
        this.cloud = cloud;
        this.journal = journal;
        this.queue = new ArrayBlockingQueue<>(queueCapacity);
        this.inferenceThreads = inferenceThreads;
        this.inferenceWorkers = Executors.newFixedThreadPool(inferenceThreads,
                Thread.ofPlatform().name("edge-inference-", 0).factory());
        this.cloudWorkers = Executors.newFixedThreadPool(cloudMaxConcurrency,
                Thread.ofPlatform().name("edge-cloud-", 0).factory());
    }

    public void start() {
        running = true;
        for (int i = 0; i < inferenceThreads; i++) {
            inferenceWorkers.execute(this::inferenceLoop);
        }
        log.info("Edge pipeline started: policy={}, queue capacity={}, inference threads={}",
                policy.name(), queue.remainingCapacity(), inferenceThreads);
    }

    /**
     * Accepts a frame from the network. Never blocks: if the queue is full, the frame is dropped
     * and recorded as such.
     *
     * @return {@code true} if the frame was queued
     */
    public boolean submit(Frame frame) {
        FrameTrace trace = new FrameTrace(frame, System.nanoTime());
        if (running && queue.offer(trace)) {
            return true;
        }
        trace.dropped();
        record(trace);
        return false;
    }

    public int queueLength() {
        return queue.size();
    }

    private void inferenceLoop() {
        while (running) {
            FrameTrace trace;
            try {
                trace = queue.poll(100, TimeUnit.MILLISECONDS);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                return;
            }
            if (trace == null) {
                continue;
            }
            try {
                process(trace);
            } catch (RuntimeException e) {
                log.error("Frame {} failed", trace.frame().frameId(), e);
                trace.failed(describe(e));
                record(trace);
            }
        }
    }

    private void process(FrameTrace trace) {
        trace.dequeued(System.nanoTime());

        long start = System.nanoTime();
        double probability = model.predict(trace.frame().jpeg());
        EdgeResult edge = new EdgeResult(probability, FrameTrace.toMs(System.nanoTime() - start));

        int queueLength = queue.size();
        PolicyContext context = PolicyContext.edgeOnly(edge.confidence(), edge.entropy(), queueLength);
        Decision decision = policy.decide(context);
        trace.edgeDone(edge, decision, queueLength);

        if (decision == Decision.ESCALATE_CLOUD) {
            cloudWorkers.execute(() -> escalate(trace));
        } else {
            finish(trace);
        }
    }

    private void escalate(FrameTrace trace) {
        long start = System.nanoTime();
        try {
            CloudResult result = cloud.infer(trace.frame().frameId(), trace.frame().jpeg());
            trace.cloudDone(result, System.nanoTime() - start);
        } catch (RuntimeException e) {
            log.warn("Cloud failed for frame {}, using edge answer: {}", trace.frame().frameId(), describe(e));
            trace.cloudFailed(describe(e), System.nanoTime() - start);
        }
        finish(trace);
    }

    private void finish(FrameTrace trace) {
        trace.finished(System.nanoTime(), System.currentTimeMillis());
        record(trace);
    }

    /** Writes the journal line; a broken journal must not kill a worker thread. */
    private void record(FrameTrace trace) {
        try {
            journal.append(trace.toRecord(policy.name()));
        } catch (RuntimeException e) {
            log.error("Cannot record frame {}", trace.frame().frameId(), e);
        }
    }

    private static String describe(Throwable e) {
        return e.getClass().getSimpleName() + ": " + e.getMessage();
    }

    /** Stops taking new frames, lets running inferences and cloud calls finish. */
    @Override
    public void close() throws InterruptedException {
        running = false;
        inferenceWorkers.shutdown();
        inferenceWorkers.awaitTermination(5, TimeUnit.SECONDS);
        cloudWorkers.shutdown();
        if (!cloudWorkers.awaitTermination(10, TimeUnit.SECONDS)) {
            cloudWorkers.shutdownNow();
        }
        if (!queue.isEmpty()) {
            log.warn("Edge pipeline stopped with {} unprocessed frames in the queue", queue.size());
        }
    }
}
