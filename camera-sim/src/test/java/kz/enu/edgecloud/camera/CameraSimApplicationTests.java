package kz.enu.edgecloud.camera;

import static org.assertj.core.api.Assertions.assertThat;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.core.env.Environment;

@SpringBootTest
class CameraSimApplicationTests {

    @Autowired
    private Environment environment;

    @Test
    void contextLoadsWithApplicationConfig() {
        assertThat(environment.getProperty("spring.application.name")).isEqualTo("camera-sim");
    }
}
