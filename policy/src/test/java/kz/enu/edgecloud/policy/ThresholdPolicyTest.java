package kz.enu.edgecloud.policy;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import kz.enu.edgecloud.common.Decision;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class ThresholdPolicyTest {

    private final ThresholdPolicy policy = new ThresholdPolicy(0.8);

    @Test
    void acceptsEdgeWhenConfidenceReachesThreshold() {
        assertThat(policy.decide(context(0.8))).isEqualTo(Decision.ACCEPT_EDGE);
        assertThat(policy.decide(context(0.95))).isEqualTo(Decision.ACCEPT_EDGE);
    }

    @Test
    void escalatesWhenConfidenceIsBelowThreshold() {
        assertThat(policy.decide(context(0.79))).isEqualTo(Decision.ESCALATE_CLOUD);
        assertThat(policy.decide(context(0.5))).isEqualTo(Decision.ESCALATE_CLOUD);
    }

    @Test
    void thresholdOfHalfNeverEscalates() {
        assertThat(new ThresholdPolicy(0.5).decide(context(0.5))).isEqualTo(Decision.ACCEPT_EDGE);
    }

    @Test
    void nameContainsThreshold() {
        assertThat(policy.name()).isEqualTo("THRESHOLD(0.80)");
    }

    @Test
    void updateIsIgnored() {
        policy.update(context(0.6), Decision.ESCALATE_CLOUD, 1.0);

        assertThat(policy.decide(context(0.6))).isEqualTo(Decision.ESCALATE_CLOUD);
    }

    @ParameterizedTest
    @ValueSource(doubles = {0.49, 1.01, Double.NaN})
    void rejectsThresholdOutsideValidRange(double tau) {
        assertThatThrownBy(() -> new ThresholdPolicy(tau)).isInstanceOf(IllegalArgumentException.class);
    }

    private static PolicyContext context(double confidence) {
        return PolicyContext.edgeOnly(confidence, 0.0, 0);
    }
}
