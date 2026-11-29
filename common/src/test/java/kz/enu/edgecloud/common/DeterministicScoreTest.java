package kz.enu.edgecloud.common;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.Random;
import org.junit.jupiter.api.Test;

class DeterministicScoreTest {

    private static final byte[] DATA = {1, 2, 3, 4, 5};

    @Test
    void sameDataAndSaltGiveSameScore() {
        assertThat(DeterministicScore.of(DATA, "edge")).isEqualTo(DeterministicScore.of(DATA.clone(), "edge"));
    }

    @Test
    void differentSaltGivesDifferentScore() {
        assertThat(DeterministicScore.of(DATA, "edge")).isNotEqualTo(DeterministicScore.of(DATA, "cloud"));
    }

    @Test
    void scoresAreSpreadOverUnitInterval() {
        Random random = new Random(42);
        int below = 0;
        int n = 2_000;
        for (int i = 0; i < n; i++) {
            byte[] data = new byte[32];
            random.nextBytes(data);
            double score = DeterministicScore.of(data, "edge");
            assertThat(score).isBetween(0.0, 1.0).isNotEqualTo(1.0);
            if (score < 0.5) {
                below++;
            }
        }
        assertThat(below).isBetween(n * 45 / 100, n * 55 / 100);
    }
}
