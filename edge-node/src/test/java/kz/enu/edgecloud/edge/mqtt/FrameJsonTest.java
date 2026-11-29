package kz.enu.edgecloud.edge.mqtt;

import static org.assertj.core.api.Assertions.assertThat;

import com.fasterxml.jackson.databind.ObjectMapper;
import kz.enu.edgecloud.common.Frame;
import org.junit.jupiter.api.Test;

/** The MQTT message format: a JSON object with the JPEG encoded as base64. */
class FrameJsonTest {

    private final ObjectMapper mapper = new ObjectMapper();

    @Test
    void frameSurvivesJsonRoundTripWithBase64Image() throws Exception {
        Frame frame = new Frame("cam-02-000007", "cam-02", 1_700_000_000_123L, 0, new byte[] {1, 2, 3});

        String json = mapper.writeValueAsString(frame);

        assertThat(json).contains("\"jpeg\":\"AQID\"");
        assertThat(mapper.readValue(json, Frame.class)).isEqualTo(frame);
    }

    @Test
    void unknownGroundTruthIsNull() throws Exception {
        String json = """
                {"frameId":"f","cameraId":"cam-01","capturedAtMs":1,"groundTruth":null,"jpeg":"AQID"}
                """;

        assertThat(mapper.readValue(json, Frame.class).groundTruth()).isNull();
    }
}
