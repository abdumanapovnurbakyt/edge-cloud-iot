package kz.enu.edgecloud.edge.cloud;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.content;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.method;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withServerError;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;

import kz.enu.edgecloud.common.CloudResult;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.http.HttpMethod;
import org.springframework.http.MediaType;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.web.client.RestClient;
import org.springframework.web.client.RestClientException;

class HttpCloudClientTest {

    private MockRestServiceServer server;
    private HttpCloudClient client;

    @BeforeEach
    void setUp() {
        RestClient.Builder builder = RestClient.builder().baseUrl("http://cloud");
        server = MockRestServiceServer.bindTo(builder).build();
        client = new HttpCloudClient(builder.build());
    }

    @Test
    void sendsRawJpegAndParsesAnswer() {
        byte[] jpeg = {(byte) 0xFF, (byte) 0xD8, 1, 2};
        server.expect(requestTo("http://cloud/infer?frameId=cam-01-000001"))
                .andExpect(method(HttpMethod.POST))
                .andExpect(content().contentType(MediaType.IMAGE_JPEG))
                .andExpect(content().bytes(jpeg))
                .andRespond(withSuccess("""
                        {"frameId":"cam-01-000001","probability":0.25,"inferenceMs":101.5,"model":"stub-cloud"}
                        """, MediaType.APPLICATION_JSON));

        CloudResult result = client.infer("cam-01-000001", jpeg);

        assertThat(result).isEqualTo(new CloudResult("cam-01-000001", 0.25, 101.5, "stub-cloud"));
        server.verify();
    }

    @Test
    void serverErrorBecomesException() {
        server.expect(requestTo("http://cloud/infer?frameId=f")).andRespond(withServerError());

        assertThatThrownBy(() -> client.infer("f", new byte[] {1})).isInstanceOf(RestClientException.class);
    }
}
