package kz.enu.edgecloud.common;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.assertj.core.api.Assertions.within;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

class BinaryPredictionTest {

    @Test
    void labelUsesHalfAsBoundary() {
        assertThat(BinaryPrediction.label(0.49)).isZero();
        assertThat(BinaryPrediction.label(0.5)).isEqualTo(1);
        assertThat(BinaryPrediction.label(0.9)).isEqualTo(1);
    }

    @Test
    void confidenceIsSymmetric() {
        assertThat(BinaryPrediction.confidence(0.1)).isCloseTo(0.9, within(1e-12));
        assertThat(BinaryPrediction.confidence(0.9)).isCloseTo(0.9, within(1e-12));
        assertThat(BinaryPrediction.confidence(0.5)).isEqualTo(0.5);
    }

    @Test
    void entropyIsZeroForCertainAndOneForCoinFlip() {
        assertThat(BinaryPrediction.entropy(0.0)).isZero();
        assertThat(BinaryPrediction.entropy(1.0)).isZero();
        assertThat(BinaryPrediction.entropy(0.5)).isCloseTo(1.0, within(1e-12));
        assertThat(BinaryPrediction.entropy(0.2)).isCloseTo(BinaryPrediction.entropy(0.8), within(1e-12));
    }

    @ParameterizedTest
    @ValueSource(doubles = {-0.01, 1.01, Double.NaN})
    void rejectsValuesOutsideUnitInterval(double p) {
        assertThatThrownBy(() -> BinaryPrediction.confidence(p)).isInstanceOf(IllegalArgumentException.class);
    }
}
