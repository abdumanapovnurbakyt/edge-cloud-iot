package kz.enu.edgecloud.policy;

import kz.enu.edgecloud.common.Decision;

/**
 * Decides for every frame whether to accept the edge answer or escalate the frame to the cloud.
 *
 * <p>Implementations must be safe to call from several threads.
 */
public interface OffloadingPolicy {

    /** Human-readable name written to the journal, e.g. {@code THRESHOLD(0.80)}. */
    String name();

    /** Chooses an action for the frame described by {@code context}. */
    Decision decide(PolicyContext context);

    /**
     * Feedback after the outcome of a decision is known. Learning policies (LinUCB and others)
     * update their model here; static policies ignore it.
     */
    default void update(PolicyContext context, Decision decision, double reward) {
        // static policies do not learn
    }
}
