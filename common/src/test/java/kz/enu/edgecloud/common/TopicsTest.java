package kz.enu.edgecloud.common;

import static org.assertj.core.api.Assertions.assertThat;

import org.junit.jupiter.api.Test;

class TopicsTest {

    @Test
    void cameraTopicMatchesSubscriptionFilter() {
        String topic = Topics.frames("cam-07");

        assertThat(topic).isEqualTo("cameras/cam-07/frames");
        assertThat(topic).matches(Topics.ALL_FRAMES.replace("+", "[^/]+"));
    }
}
