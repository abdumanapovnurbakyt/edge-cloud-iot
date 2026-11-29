package kz.enu.edgecloud.edge;

import static org.assertj.core.api.Assertions.assertThat;

import kz.enu.edgecloud.edge.pipeline.EdgePipeline;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.core.env.Environment;

@SpringBootTest(properties = "edge.mqtt.enabled=false")
class EdgeNodeApplicationTests {

    @Autowired
    private Environment environment;

    @Autowired
    private EdgePipeline pipeline;

    @Test
    void contextLoadsWithApplicationConfig() {
        assertThat(environment.getProperty("spring.application.name")).isEqualTo("edge-node");
        assertThat(pipeline.queueLength()).isZero();
    }
}
