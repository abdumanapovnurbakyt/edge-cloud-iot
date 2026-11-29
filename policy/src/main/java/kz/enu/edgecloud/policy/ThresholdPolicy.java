package kz.enu.edgecloud.policy;

import java.util.Locale;
import kz.enu.edgecloud.common.Decision;

/**
 * Baseline policy: accept the edge answer when its confidence reaches the threshold τ,
 * otherwise escalate to the cloud.
 */
public final class ThresholdPolicy implements OffloadingPolicy {

    private final double threshold;

    /**
     * @param threshold τ in [0.5, 1]: 0.5 never escalates, 1.0 escalates almost everything
     */
    public ThresholdPolicy(double threshold) {
        if (!(threshold >= 0.5 && threshold <= 1.0)) {
            throw new IllegalArgumentException("threshold must be in [0.5, 1], got " + threshold);
        }
        this.threshold = threshold;
    }

    public double threshold() {
        return threshold;
    }

    @Override
    public String name() {
        return String.format(Locale.ROOT, "THRESHOLD(%.2f)", threshold);
    }

    @Override
    public Decision decide(PolicyContext context) {
        return context.edgeConfidence() >= threshold ? Decision.ACCEPT_EDGE : Decision.ESCALATE_CLOUD;
    }
}
