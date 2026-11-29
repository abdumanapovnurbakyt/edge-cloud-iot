package kz.enu.edgecloud.camera;

import static org.assertj.core.api.Assertions.assertThat;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.core.env.Environment;

@SpringBootTest(properties = "camera.autostart=false")
class CameraSimApplicationTests {

    @Autowired
    private Environment environment;

    @Autowired
    private CameraProperties properties;

    @Test
    void contextLoadsWithApplicationConfig() {
        assertThat(environment.getProperty("spring.application.name")).isEqualTo("camera-sim");
        assertThat(properties.source()).isEqualTo(CameraProperties.Source.SYNTHETIC);
        assertThat(properties.count() * properties.framesPerCamera()).isEqualTo(100);
    }
}
